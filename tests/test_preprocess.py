import json

import pandas as pd

from movie_recommender.preprocess import build_metadata, clean_ratings, load_metadata, save_outputs


def test_metadata_retains_catalog_and_round_trips_lists(tmp_path, sample_data):
    cache = {862: {"status": "ok", "fetched_at": "2026-01-01", "data": {
        "overview": "  Toys  are alive. ", "cast": ['Actor, with "quotes"'],
        "director": ["A Director"], "keywords": ["toys"], "poster_path": "/toy.jpg",
    }}}
    metadata = build_metadata(sample_data, cache)
    assert len(metadata) == len(sample_data.movies)
    assert metadata["movieId"].is_unique
    first = metadata.iloc[0]
    assert first["clean_title"] == "Toy Story"
    assert first["year"] == 1995
    assert first["rating_count"] == 2
    assert first["rating_mean"] == 4.5
    assert json.loads(first["tags"]) == ["fun movie"]
    assert json.loads(first["cast"]) == ['Actor, with "quotes"']
    assert "a_director" in first["content_text"]
    assert metadata.iloc[1]["tmdb_status"] == "not_requested"
    unknown = metadata.iloc[2]
    assert unknown["tmdb_status"] == "missing_id"
    assert unknown["rating_count"] == 0
    assert pd.isna(unknown["rating_mean"])
    assert pd.isna(unknown["year"])
    assert json.loads(unknown["genres"]) == []
    report = save_outputs(sample_data, metadata, tmp_path)
    restored = load_metadata(tmp_path / "movies_metadata.csv")
    assert restored.iloc[0]["imdbId"] == "0114709"
    assert restored.iloc[2]["overview"] == ""
    assert pd.isna(restored.iloc[2]["tmdbId"])
    assert report["duplicate_ratings_removed"] == 1
    assert report["catalog_sparsity"] == 0.5


def test_year_fallback_and_error_status(sample_data):
    sample_data.links.loc[2, "tmdbId"] = 10
    cache = {
        10: {"status": "ok", "fetched_at": "now", "data": {"release_date": "1982-01-01"}},
        99: {"status": "error", "fetched_at": "now", "data": {"error": "http_503"}},
    }
    result = build_metadata(sample_data, cache)
    assert result.iloc[2]["year"] == 1982
    assert result.iloc[1]["tmdb_status"] == "error"
    assert result.iloc[1]["overview"] == ""


def test_latest_duplicate_rating_wins(sample_data):
    ratings = clean_ratings(sample_data.ratings)
    assert len(ratings) == 3
    assert ratings.iloc[0]["rating"] == 4
    assert str(ratings["rated_at"].dtype) == "datetime64[ns, UTC]"

