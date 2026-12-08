import pandas as pd
import pytest

from movie_recommender.data import MovieLensData


@pytest.fixture
def sample_data():
    return MovieLensData(
        movies=pd.DataFrame({
            "movieId": [1, 2, 3], "title": ["Toy Story (1995)", "Another (2001)", "Unknown title"],
            "genres": ["Adventure|Animation", "Drama", "(no genres listed)"],
        }),
        links=pd.DataFrame({
            "movieId": [1, 2, 3], "imdbId": pd.Series(["0114709", "0000002", "0000003"], dtype="string"),
            "tmdbId": pd.Series([862, 99, None], dtype="Int64"),
        }),
        ratings=pd.DataFrame({
            "userId": [1, 1, 1, 2], "movieId": [1, 1, 2, 1],
            "rating": [2.0, 4.0, 3.5, 5.0], "timestamp": [1, 3, 2, 4],
        }),
        tags=pd.DataFrame({
            "userId": [1, 2, 1], "movieId": [1, 1, 2],
            "tag": ["  FUN   movie ", "fun movie", None], "timestamp": [1, 2, 3],
        }),
    )


@pytest.fixture
def tmdb_payload():
    return {
        "overview": " A story about toys. ", "poster_path": "/toy.jpg", "release_date": "1995-11-22",
        "credits": {
            "cast": [{"name": f"Actor {i}", "order": i} for i in [6, 4, 2, 1, 0, 5, 3]],
            "crew": [{"name": "A Director", "job": "Director"}, {"name": "A Writer", "job": "Writer"}],
        },
        "keywords": {"keywords": [{"name": "friendship"}, {"name": "toys"}]},
    }


@pytest.fixture
def web_assets(tmp_path):
    """Small trained catalog for real API/Streamlit integration without network calls."""
    from movie_recommender.hybrid import HybridRecommender
    from movie_recommender.preprocess import build_metadata, save_outputs

    movies = pd.DataFrame({
        "movieId": range(1, 10),
        "title": ["Toy Story (1995)", "Space Story (1998)", "Adventure (2001)", "Courtroom (2002)",
                  "Witness, The (2003)", "Orchestra (2004)", "Jokes (2005)", "Quiet Film (2006)", "Unknown"],
        "genres": ["Adventure|Animation", "Adventure|Animation", "Adventure", "Drama", "Drama", "Musical", "Comedy", "Adventure", "(no genres listed)"],
    })
    ratings = pd.DataFrame([(1, 1, 4.5, 1), (1, 4, 2.0, 2), (2, 2, 4.0, 3), (2, 3, 4.0, 4),
                            (2, 5, 5.0, 5), (2, 6, 3.0, 6), (2, 7, 4.0, 7), (2, 8, 3.0, 8), (3, 5, 4.0, 9)],
                           columns=["userId", "movieId", "rating", "timestamp"])
    links = pd.DataFrame({"movieId": range(1, 10), "imdbId": [str(mid).zfill(7) for mid in range(1, 10)],
                          "tmdbId": pd.Series([None] * 9, dtype="Int64")})
    tags = pd.DataFrame(columns=["userId", "movieId", "tag", "timestamp"])
    data = MovieLensData(ratings, movies, links, tags)
    metadata = build_metadata(data, {})
    save_outputs(data, metadata, tmp_path)
    model = HybridRecommender(backend="scipy", n_factors=2).fit(ratings, metadata)
    model_path = model.save(tmp_path / "hybrid.joblib")
    return {"metadata_path": tmp_path / "movies_metadata.csv", "model_path": model_path,
            "session_path": tmp_path / "visitors.sqlite3"}


@pytest.fixture
def web_client(web_assets):
    from fastapi.testclient import TestClient
    from api.main import create_app

    with TestClient(create_app(**web_assets)) as client:
        yield client

