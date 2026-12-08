"""Behavioral checks for base models, cold starts and persistence."""

import json

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from movie_recommender.collaborative import CollaborativeRecommender, _load_surprise
from movie_recommender.content import ContentRecommender, build_content_text
from movie_recommender.popularity import PopularityRecommender
from movie_recommender.preprocess import build_metadata, clean_ratings, save_outputs
from movie_recommender.train_models import train_and_save_models


@pytest.fixture
def catalog():
    # Unsorted, nonconsecutive IDs catch accidental use of movie IDs as row indices.
    return pd.DataFrame([
        (40, "Space romance", ["Sci-Fi", "Romance"], [], [], [], "spaceship wedding"),
        (10, "Space one", ["Sci-Fi"], ["space travel"], ["A Director"], ["A Star"], "spaceship galaxy"),
        (30, "Romance", ["Romance"], ["love"], ["B Director"], ["B Star"], "romance wedding"),
        (20, "Space two", ["Sci-Fi"], ["space travel"], ["A Director"], ["A Star"], "spaceship galaxy"),
        (50, "Unknown", [], [], [], [], ""),
        (60, "Music", ["Musical"], [], [], [], "orchestra concert"),
    ], columns=["movieId", "title", "genres", "keywords", "director", "cast", "overview"])


@pytest.fixture
def training_ratings():
    return pd.DataFrame(
        [(user, 10, 4.5) for user in range(1, 11)]
        + [(11, 20, 5.0)]
        + [(user, 30, 1.0) for user in range(1, 11)],
        columns=["userId", "movieId", "rating"],
    )


def test_feature_text_uses_all_five_fields_and_only_top_five_actors(catalog):
    catalog.at[0, "cast"] = [f"Actor {index}" for index in range(6)]
    text = build_content_text(catalog)
    assert "cast_actor_4" in text.iloc[0]
    assert "cast_actor_5" not in text.iloc[0]
    assert all(token in text.iloc[1] for token in [
        "genres_sci_fi", "keywords_space_travel", "director_a_director", "cast_a_star", "spaceship galaxy",
    ])
    encoded = catalog.copy()
    for column in ("genres", "keywords", "director", "cast"):
        encoded[column] = encoded[column].map(json.dumps)
    assert text.equals(build_content_text(encoded))
    assert "space one" not in text.iloc[1]  # A title alone must not become a feature.


def test_similarity_ranking_excludes_seed_and_zero_matches(catalog):
    model = ContentRecommender().fit(catalog)
    result = model.get_similar_movies(10, n=99)
    assert result["movieId"].tolist() == [20, 40]
    assert result.iloc[0]["score"] == pytest.approx(1.0)
    assert result["score"].between(0, 1).all()
    assert model.get_similar_movies(10, n=0).empty


def test_profile_is_cosine_of_the_mean_vector_and_excludes_all_likes(catalog):
    model = ContentRecommender().fit(catalog)
    result = model.get_profile_recommendations([10, 30], n=99)
    vectors = model.movie_vectors_.toarray()
    mean = (vectors[model.movie_index_[10]] + vectors[model.movie_index_[30]]) / 2
    candidate = vectors[model.movie_index_[40]]
    expected = np.dot(mean, candidate) / (np.linalg.norm(mean) * np.linalg.norm(candidate))
    actual = result.set_index("movieId").loc[40, "score"]
    assert actual == pytest.approx(expected)
    assert set(result["movieId"]).isdisjoint({10, 30})
    assert_frame_equal(result, model.get_profile_recommendations([10, 30, 10], n=99))


def test_content_empty_unknown_and_malformed_inputs_are_explicit(catalog):
    model = ContentRecommender().fit(catalog)
    with pytest.raises(KeyError, match="999"):
        model.get_similar_movies(999)
    with pytest.raises(ValueError, match="at least one"):
        model.get_profile_recommendations([])
    with pytest.raises(ValueError, match="no usable"):
        model.get_similar_movies(50)
    with pytest.raises(ValueError, match="No usable content"):
        ContentRecommender().fit(catalog.loc[catalog["movieId"] == 50])
    catalog.at[0, "genres"] = "not-json"
    with pytest.raises(ValueError, match="JSON arrays"):
        ContentRecommender().fit(catalog)


def test_profile_tolerates_some_missing_content(catalog):
    model = ContentRecommender().fit(catalog)
    # A zero vector changes the profile magnitude but not its cosine direction.
    assert_frame_equal(model.get_profile_recommendations([10, 50]), model.get_similar_movies(10))


@pytest.mark.parametrize("backend", ["scipy", "surprise"])
def test_collaborative_recommendations_and_reload(tmp_path, catalog, training_ratings, backend):
    if backend == "surprise":
        try:
            _load_surprise()
        except (ImportError, ValueError, OSError):
            pytest.skip("Optional Surprise backend is unavailable")
    model = CollaborativeRecommender(backend=backend, n_factors=2).fit(training_ratings, catalog)
    assert model.get_watched_movies(1) == frozenset({10, 30})
    before = model.recommend_for_user(1, n=99)
    assert set(before["movieId"]) == {20, 40, 50, 60}
    assert before["score"].between(0.5, 5).all()
    assert before["score"].is_monotonic_decreasing
    assert model.recommend_for_user(1, n=0).empty
    for user, movie in [(1, 10), (999, 10), (1, 999), (999, 999)]:
        assert 0.5 <= model.predict_rating(user, movie) <= 5
    assert len(model.recommend_for_user(999, n=99)) == len(catalog)
    restored = CollaborativeRecommender.load(model.save(tmp_path / "cf.joblib"))
    assert_frame_equal(before, restored.recommend_for_user(1, n=99))
    assert restored.predict_rating(1, 10) == model.predict_rating(1, 10)
    assert restored.get_watched_movies(1) == model.get_watched_movies(1)


def test_user_who_has_seen_entire_catalog_gets_no_recommendations(sample_data):
    model = CollaborativeRecommender(backend="scipy").fit(clean_ratings(sample_data.ratings), sample_data.movies.iloc[:2])
    result = model.recommend_for_user(1)
    assert result.empty
    assert list(result.columns) == ["movieId", "title", "score"]


def test_popularity_matches_formula_and_ignores_full_dataset_statistics(catalog, training_ratings):
    catalog["rating_mean"] = 4.99  # These could include held-out data; never read them.
    catalog["rating_count"] = 10000
    model = PopularityRecommender(min_votes=5).fit(training_ratings, catalog)
    c = 60 / 21
    assert model.global_mean_ == pytest.approx(c)
    scores = model.recommend(n=99, eligible_only=False).set_index("movieId")
    assert scores.loc[10, "score"] == pytest.approx((10 * 4.5 + 5 * c) / 15)
    assert scores.loc[20, "score"] == pytest.approx((1 * 5.0 + 5 * c) / 6)
    assert scores.loc[10, "score"] > scores.loc[20, "score"]
    assert scores.loc[50, "score"] == pytest.approx(c)
    assert pd.isna(scores.loc[50, "rating_mean"])
    assert model.recommend(n=99)["movieId"].tolist() == [10, 30]
    assert model.recommend(exclude_movie_ids=[10])["movieId"].tolist() == [30]


def test_default_popularity_threshold_uses_training_counts(catalog, training_ratings):
    model = PopularityRecommender().fit(training_ratings, catalog)
    assert model.min_votes_ == pytest.approx(np.quantile([10, 1, 10], 0.9))
    assert model.recommend(n=0).empty
    assert model.recommend(n=99, exclude_movie_ids=catalog["movieId"]).empty


def test_content_and_popularity_reload_preserve_results(tmp_path, catalog, training_ratings):
    content = ContentRecommender().fit(catalog)
    restored_content = ContentRecommender.load(content.save(tmp_path / "content.joblib"))
    assert_frame_equal(content.get_similar_movies(10), restored_content.get_similar_movies(10))
    assert_frame_equal(content.get_profile_recommendations([10, 30]), restored_content.get_profile_recommendations([10, 30]))
    popularity = PopularityRecommender(min_votes=1).fit(training_ratings, catalog)
    restored_popularity = PopularityRecommender.load(popularity.save(tmp_path / "popularity.joblib"))
    assert_frame_equal(popularity.recommend(), restored_popularity.recommend())
    with pytest.raises(TypeError, match="PopularityRecommender"):
        PopularityRecommender.load(tmp_path / "content.joblib")


@pytest.mark.parametrize("model", [ContentRecommender(), CollaborativeRecommender(), PopularityRecommender()])
def test_unfitted_models_cannot_be_saved(tmp_path, model):
    with pytest.raises(RuntimeError, match="not fitted"):
        model.save(tmp_path / "unfitted.joblib")


@pytest.mark.parametrize("n", [-1, 1.5, True])
def test_recommendation_count_validation(catalog, n):
    with pytest.raises(ValueError, match="nonnegative integer"):
        ContentRecommender().fit(catalog).get_similar_movies(10, n=n)


def test_duplicate_movie_ids_and_unknown_training_movies_are_rejected(catalog, training_ratings):
    with pytest.raises(ValueError, match="unique"):
        ContentRecommender().fit(pd.concat([catalog, catalog.iloc[:1]]))
    short_catalog = catalog[catalog["movieId"] != 10]
    with pytest.raises(ValueError, match="absent from the catalog"):
        CollaborativeRecommender().fit(training_ratings, short_catalog)
    with pytest.raises(ValueError, match="absent from the catalog"):
        PopularityRecommender().fit(training_ratings, short_catalog)


def test_training_entry_point_creates_loadable_artifacts(tmp_path, sample_data):
    prepared = tmp_path / "prepared"
    output = tmp_path / "models"
    save_outputs(sample_data, build_metadata(sample_data, {}), prepared)
    summary = train_and_save_models(
        prepared / "movies_metadata.csv", prepared / "ratings_clean.csv", output, backend="scipy", n_factors=2,
    )
    assert summary["ratings"] == 3
    assert len(summary["metadata_sha256"]) == 64
    assert summary["collaborative_backend"] == "scipy_truncated_svd"
    assert (output / "training_summary.json").exists()
    assert ContentRecommender.load(output / "content.joblib").movie_vectors_.shape[0] == 3
    assert CollaborativeRecommender.load(output / "collaborative.joblib").recommend_for_user(1)["movieId"].tolist() == [3]
    assert not PopularityRecommender.load(output / "popularity.joblib").recommend().empty
