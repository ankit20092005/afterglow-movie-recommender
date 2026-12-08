"""HTTP contracts, feedback isolation and model startup behavior."""

from unittest.mock import Mock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from movie_recommender.hybrid import HybridRecommender


def onboard(client, favorites=None):
    response = client.post("/recommend", json={"liked_movie_ids": favorites or [1, 2, 3], "favorite_genres": ["Drama"], "n": 10})
    assert response.status_code == 200, response.text
    return response.json()


def test_search_detail_genres_and_poster(web_client):
    assert web_client.get("/health").json()["data_ready"] is True
    found = web_client.get("/movies/search?q=toy").json()
    assert found["total"] == 1
    assert found["items"][0]["title"] == "Toy Story"
    assert found["items"][0]["year"] == 1995
    assert found["items"][0]["genres"] == ["Adventure", "Animation"]
    assert web_client.get("/movies/search?q=The%20Witness").json()["total"] == 1
    assert web_client.get("/movie/9").json()["year"] is None
    assert web_client.get("/movie/999").status_code == 404
    assert web_client.get("/movies/search?limit=0").status_code == 422
    assert web_client.get("/movies/search?q=%5B").json()["items"] == []
    poster = web_client.get(found["items"][0]["poster_url"])
    assert poster.status_code == 200
    assert "image/svg+xml" in poster.headers["content-type"]
    assert "Toy Story" in poster.text
    assert "Drama" in web_client.get("/genres").json()["genres"]


def test_api_returns_personalized_sections_and_explanations(web_client):
    data = onboard(web_client)
    assert {1, 2, 3}.isdisjoint(item["movie_id"] for item in data["items"])
    assert data["because"]["title"].startswith("Because you watched")
    assert data["genre_rows"][0]["title"] == "Top picks in Drama"
    assert all(item["reason"].startswith("Because you liked") for item in data["items"])
    assert all(0 <= item["predicted_score"] <= 1 for item in data["items"])
    existing = web_client.post("/recommend", json={"user_id": 1}).json()
    assert {1, 4}.isdisjoint(item["movie_id"] for item in existing["items"])
    preferences = web_client.post("/recommend", json={"liked_movie_ids": [1, 2, 3], "favorite_genres": ["Drama", "Comedy", "Adventure"]}).json()
    assert [row["genre"] for row in preferences["genre_rows"]] == ["Drama", "Comedy", "Adventure"]


def test_rating_changes_profile_and_does_not_leak_to_another_visitor(web_client):
    first, second = onboard(web_client), onboard(web_client)
    header = {"X-Session-ID": first["session_id"]}
    rating = web_client.post("/rate", headers=header, json={"movie_id": 5, "rating": 5})
    assert rating.status_code == 200
    updated = web_client.post("/recommend", headers=header, json={"n": 10}).json()
    assert 5 not in {item["movie_id"] for item in updated["items"]}
    assert 4 in {item["movie_id"] for item in updated["items"]}  # New Drama preference has an effect.
    unchanged = web_client.post("/recommend", headers={"X-Session-ID": second["session_id"]}, json={"n": 10}).json()
    assert unchanged["items"] == second["items"]
    assert unchanged["ratings"] == {}
    assert web_client.post("/rate", headers=header, json={"movie_id": 5, "rating": 1}).status_code == 200
    revised = web_client.post("/recommend", headers=header, json={"n": 10}).json()
    assert revised["ratings"] == {"5": 1}
    assert 4 not in {item["movie_id"] for item in revised["items"]}


@pytest.mark.parametrize("rating", [0, 6, -1, 2.5, True, "5"])
def test_invalid_ratings_are_rejected(web_client, rating):
    data = onboard(web_client)
    response = web_client.post("/rate", headers={"X-Session-ID": data["session_id"]}, json={"movie_id": 5, "rating": rating})
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_input"


def test_validation_cors_and_missing_session(web_client):
    assert web_client.post("/recommend", json={}).status_code == 422
    assert web_client.post("/recommend", json={"liked_movie_ids": [1, 1, 2]}).status_code == 422
    assert web_client.post("/recommend", json={"liked_movie_ids": [1, 2, 999]}).status_code == 404
    assert web_client.post("/recommend", json={"liked_movie_ids": [1, 2, 3], "favorite_genres": ["Imaginary"]}).status_code == 422
    assert web_client.post("/rate", json={"movie_id": 1, "rating": 4}).status_code == 422
    assert web_client.post("/recommend", headers={"X-Session-ID": "not-a-token"}, json={}).status_code == 422
    preflight = web_client.options("/recommend", headers={"Origin": "http://localhost:8501", "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "X-Session-ID,Content-Type"})
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == "http://localhost:8501"
    forbidden = web_client.get("/genres", headers={"Origin": "https://unrelated.example"})
    assert "access-control-allow-origin" not in forbidden.headers


def test_models_load_once_and_ratings_survive_restart(web_assets, monkeypatch):
    loader = Mock(wraps=HybridRecommender.load)
    monkeypatch.setattr(HybridRecommender, "load", loader)
    app = create_app(**web_assets)
    with TestClient(app) as client:
        model = app.state.service.model
        original_counts = model.user_counts_.copy()
        original_vectors = model.content_.movie_vectors_.copy()
        data = onboard(client)
        header = {"X-Session-ID": data["session_id"]}
        client.post("/rate", headers=header, json={"movie_id": 5, "rating": 5})
        client.post("/recommend", headers=header, json={})
        client.get("/movies/search?q=Toy")
        assert loader.call_count == 1
        assert model.user_counts_ == original_counts
        assert (model.content_.movie_vectors_ != original_vectors).nnz == 0
    with TestClient(create_app(**web_assets)) as client:
        restored = client.post("/recommend", headers=header, json={}).json()
        assert restored["ratings"] == {"5": 5}


def test_missing_artifacts_return_a_friendly_unavailable_message(tmp_path):
    with TestClient(create_app(tmp_path / "missing.csv", tmp_path / "missing.joblib", tmp_path / "sessions.db")) as client:
        assert client.get("/health").status_code == 503
        result = client.get("/movies/search?q=Toy")
        assert result.status_code == 503
        assert result.json()["detail"]["code"] == "library_unavailable"
        assert str(tmp_path) not in result.text


def test_posters_use_public_https_host_behind_a_proxy(web_client, monkeypatch):
    """Container DNS addresses must not leak into browser image URLs."""
    monkeypatch.setenv("API_PUBLIC_URL", "https://movies.example.org/")
    movie = web_client.get("/movie/1").json()
    assert movie["poster_url"] == "https://movies.example.org/posters/1.svg"
    web_client.app.state.service.catalog[1]["poster_path"] = "/toy.jpg"
    assert web_client.get("/movie/1").json()["poster_url"] == "https://image.tmdb.org/t/p/w342/toy.jpg"


def test_unknown_session_and_identity_switch_are_rejected(web_client):
    unknown = "00000000-0000-4000-8000-000000000000"
    missing = web_client.post("/rate", headers={"X-Session-ID": unknown}, json={"movie_id": 1, "rating": 5})
    assert missing.status_code == 404
    assert missing.json()["detail"]["code"] == "session_not_found"
    profile = onboard(web_client)
    switched = web_client.post("/recommend", headers={"X-Session-ID": profile["session_id"]}, json={"user_id": 1})
    assert switched.status_code == 409
