"""Regional catalog integrity, session migration and end-to-end filtering."""

import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from api.main import create_app
from app.client import MovieAPI, MovieAPIError
from app.ui import search_movies, available_genres
from movie_recommender.hybrid import HybridRecommender
from movie_recommender.preprocess import load_metadata
from movie_recommender.regional_catalog import extend_catalog, SEED_PATH
from movie_recommender.web_service import SessionStore


def test_catalog_expansion_preserves_ids_ratings_and_is_repeatable(web_assets):
    original = load_metadata(web_assets["metadata_path"])
    expanded = extend_catalog(original)
    again = extend_catalog(expanded)
    assert expanded.movieId.is_unique
    assert set(original.movieId).issubset(expanded.movieId)
    assert len(expanded) == len(again)
    assert expanded.movieId.tolist() == again.movieId.tolist()
    added = expanded.loc[~expanded.movieId.isin(original.movieId)]
    assert added.cinema.value_counts().to_dict() == {"bollywood": 24, "bengali": 24}
    assert added.rating_count.eq(0).all()
    assert added.rating_mean.isna().all()
    assert expanded.loc[expanded.movieId.isin(original.movieId), "cinema"].eq("").all()


def test_imdb_match_reuses_movielens_id_and_preserves_votes(web_assets, tmp_path):
    movies = load_metadata(web_assets["metadata_path"])
    record = next(item for item in json.loads(SEED_PATH.read_text(encoding="utf-8")))
    movies.loc[0, "imdbId"] = record["imdb_id"]
    source = tmp_path / "seed.json"
    source.write_text(json.dumps([record]), encoding="utf-8")
    updated = extend_catalog(movies, source)
    assert len(updated) == len(movies)
    assert updated.loc[0, "movieId"] == movies.loc[0, "movieId"]
    assert updated.loc[0, "rating_count"] == movies.loc[0, "rating_count"]
    assert updated.loc[0, "clean_title"] == "3 Idiots"


def test_existing_session_database_is_migrated_without_losing_feedback(tmp_path):
    path = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE visitors (token TEXT PRIMARY KEY, user_id INTEGER, favorites TEXT, genres TEXT, updated REAL)")
        db.execute("INSERT INTO visitors VALUES ('old',NULL,'[1,2,3]','[]',0)")
    store = SessionStore(path)
    assert store.get("old").cinema == "all"
    store.rate("old", 4, 5)
    store.preferences("old", [1, 2, 3], [], "bengali")
    restored = SessionStore(path).get("old")
    assert restored.cinema == "bengali"
    assert restored.ratings == {4: 5}


def test_international_subtitle_matches_when_legacy_imdb_id_differs(web_assets, tmp_path):
    movies = load_metadata(web_assets["metadata_path"])
    movies.loc[0, ["clean_title", "year", "imdbId"]] = ["Lagaan: Once Upon a Time in India", 2001, "0282674"]
    record = next(item for item in json.loads(SEED_PATH.read_text(encoding="utf-8")) if item["title"] == "Lagaan")
    source = tmp_path / "lagaan.json"
    source.write_text(json.dumps([record]), encoding="utf-8")
    updated = extend_catalog(movies, source)
    assert len(updated) == len(movies)
    assert updated.loc[0, "clean_title"] == "Lagaan"
    assert updated.loc[0, "movieId"] == movies.loc[0, "movieId"]


@pytest.fixture
def regional_client(web_assets, tmp_path):
    metadata = extend_catalog(load_metadata(web_assets["metadata_path"]))
    metadata_path = tmp_path / "regional.csv"
    metadata.to_csv(metadata_path, index=False)
    ratings = pd.read_csv(web_assets["metadata_path"].with_name("ratings_clean.csv"))
    model_path = HybridRecommender(backend="scipy", n_factors=2).fit(ratings, metadata).save(tmp_path / "regional.joblib")
    with TestClient(create_app(metadata_path, model_path, tmp_path / "regional_sessions.db")) as client:
        yield client


@pytest.mark.parametrize("cinema,seeds,query", [
    ("bollywood", ["Dangal", "3 Idiots", "Lagaan"], "Dangal"),
    ("bengali", ["Pather Panchali", "Charulata", "Mahanagar"], "পথের পাঁচালী"),
])
def test_regional_search_and_every_recommendation_row_are_filtered(regional_client, cinema, seeds, query):
    result = regional_client.get("/movies/search", params={"q": query, "cinema": cinema}).json()
    assert result["items"] and all(movie["cinema"] == cinema for movie in result["items"])
    favorites = [regional_client.get("/movies/search", params={"q": title, "cinema": cinema}).json()["items"][0]["movie_id"] for title in seeds]
    response = regional_client.post("/recommend", json={"liked_movie_ids": favorites, "cinema": cinema, "favorite_genres": ["Drama"]})
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["items"]
    rows = [data["items"], data["because"]["items"], *[row["items"] for row in data["genre_rows"]]]
    assert all(movie["cinema"] == cinema for row in rows for movie in row)
    assert all(movie["movie_id"] not in favorites for row in rows for movie in row)
    assert all(0 <= movie["predicted_score"] <= 1 for row in rows for movie in row)
    header = {"X-Session-ID": data["session_id"]}
    movie_id = data["items"][0]["movie_id"]
    assert regional_client.post("/rate", headers=header, json={"movie_id": movie_id, "rating": 5}).status_code == 200
    refreshed = regional_client.post("/recommend", headers=header, json={}).json()
    assert refreshed["cinema"] == cinema
    assert movie_id not in {movie["movie_id"] for movie in refreshed["items"]}
    assert regional_client.get("/movies/search?cinema=invalid").status_code == 422


def test_cinema_picker_filters_onboarding_and_homepage(regional_client, monkeypatch):
    def request(self, method, path, body=None, session_id=None, params=None):
        response = regional_client.request(method, path, json=body, params=params,
                                           headers={"X-Session-ID": session_id} if session_id else {})
        if response.status_code >= 400:
            raise MovieAPIError(response.json()["detail"]["message"])
        return response.json()
    monkeypatch.setattr(MovieAPI, "request", request)
    search_movies.clear()
    available_genres.clear()
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app/streamlit_app.py", default_timeout=30).run()
    app.radio[0].set_value("bengali").run()
    for title in ["Pather Panchali", "Charulata", "Mahanagar"]:
        app.text_input[0].input(title).run()
        next(button for button in app.button if button.label == "Add to favorites").click().run()
    next(button for button in app.button if button.label == "Find my next movie").click().run()
    assert not app.exception
    assert all(movie["cinema"] == "bengali" for movie in app.session_state["home_data"]["items"])
    app.radio[0].set_value("bollywood").run()
    assert not app.exception
    assert all(movie["cinema"] == "bollywood" for movie in app.session_state["home_data"]["items"])
