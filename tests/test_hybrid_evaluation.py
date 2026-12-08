"""Cold-start behavior, metric arithmetic and held-out-data isolation."""

import json
import io
from contextlib import redirect_stdout
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics.pairwise import cosine_similarity

from movie_recommender.content import ContentRecommender
from movie_recommender.evaluate import run_evaluation
from movie_recommender.evaluation import ranking_metrics, score_holdout, temporal_split
from movie_recommender.hybrid import HybridRecommender, OnboardingRequired, normalize_ratings
from movie_recommender.preprocess import build_metadata, save_outputs
from movie_recommender.data import MovieLensData


@pytest.fixture
def hybrid_data():
    movies = pd.DataFrame({
        "movieId": list(range(1, 8)), "title": [f"Movie {i}" for i in range(1, 8)],
        "genres": ['["Sci-Fi"]', '["Sci-Fi"]', '["Drama"]', '["Drama"]', '["Sci-Fi"]', '["Comedy"]', '["Documentary"]'],
        "keywords": ["[]"] * 7, "director": ["[]"] * 7, "cast": ["[]"] * 7,
        "overview": ["space", "space", "court", "law", "space", "jokes", "unseenonlyword"],
    })
    ratings = pd.DataFrame([(1, 1, 5.0), (1, 3, 2.0), (2, 1, 4.5), (2, 2, 4.0), (2, 3, 3.0), (2, 4, 4.0)],
                           columns=["userId", "movieId", "rating"])
    return movies, ratings


def test_fixed_scale_and_adaptive_weight(hybrid_data):
    movies, ratings = hybrid_data
    assert np.allclose(normalize_ratings(np.array([0.5, 2.75, 5.0, 9])), [0, 0.5, 1, 1])
    model = HybridRecommender(alpha_max=0.8, history_scale=5, backend="scipy").fit(ratings, movies)
    assert model.user_alpha(None) == 0
    assert 0 < model.user_alpha(1) < model.user_alpha(2) < 0.8
    assert model.user_alpha(1) == pytest.approx(0.8 * 2 / 7)


@pytest.mark.parametrize("ceiling", [0.0, 0.5, 1.0])
def test_blend_stays_bounded_at_alpha_extremes(hybrid_data, ceiling):
    """Changing the blend must preserve score bounds and watched-item exclusion."""
    movies, ratings = hybrid_data
    model = HybridRecommender(alpha_max=ceiling, backend="scipy").fit(ratings, movies)
    recommendations = model.recommend(user_id=1, n=10)
    assert not recommendations.empty
    assert recommendations.score.between(0, 1).all()
    assert recommendations.alpha.between(0, ceiling).all()
    assert {1, 3}.isdisjoint(recommendations.movieId)
    if ceiling == 0:
        assert np.allclose(recommendations.score, recommendations.content_score)


def test_new_user_requires_favorites_and_never_calls_svd(hybrid_data, monkeypatch):
    movies, ratings = hybrid_data
    model = HybridRecommender(backend="scipy").fit(ratings, movies)
    with pytest.raises(OnboardingRequired, match="favorite"):
        model.recommend()
    with pytest.raises(OnboardingRequired):
        model.recommend(user_id=999, liked_movie_ids=[1, 1, 2])
    monkeypatch.setattr(model.collaborative_, "predict_rating", Mock(side_effect=AssertionError("Cold user called SVD")))
    result = model.recommend(liked_movie_ids=[1, 2, 3], n=10)
    assert result["alpha"].eq(0).all()
    assert np.allclose(result["score"], result["content_score"])
    assert set(result["movieId"]).isdisjoint({1, 2, 3})


def test_new_movie_uses_content_only_and_history_is_excluded(hybrid_data):
    movies, ratings = hybrid_data
    model = HybridRecommender(alpha_max=1, backend="scipy").fit(ratings, movies)
    result = model.recommend(user_id=1, n=10).set_index("movieId")
    assert {1, 3}.isdisjoint(result.index)
    assert result.loc[5, "is_new_movie"]
    assert result.loc[5, "alpha"] == 0
    assert result.loc[5, "score"] == result.loc[5, "content_score"]
    assert result.loc[2, "alpha"] == model.user_alpha(1)
    assert result.loc[2, "score"] == pytest.approx(result.loc[2, "alpha"] * result.loc[2, "collaborative_score"] + (1-result.loc[2, "alpha"]) * result.loc[2, "content_score"])


def test_explanation_references_most_similar_liked_history(hybrid_data):
    movies, ratings = hybrid_data
    model = HybridRecommender(backend="scipy").fit(ratings, movies)
    result = model.recommend(user_id=2, n=10)
    likes = model.liked_by_user_[2]
    rows = [model.movie_index_[mid] for mid in likes]
    for row in result.itertuples():
        similarities = cosine_similarity(model.content_.movie_vectors_[model.movie_index_[row.movieId]], model.content_.movie_vectors_[rows]).ravel()
        if similarities.max() > 0:
            assert row.source_movie_id == likes[int(np.argmax(similarities))]
            assert row.reason == f"Because you liked Movie {row.source_movie_id}"


def test_no_positive_history_does_not_invent_likes(hybrid_data):
    movies, ratings = hybrid_data
    ratings.loc[ratings["userId"] == 1, "rating"] = 1.0
    model = HybridRecommender(backend="scipy").fit(ratings, movies)
    result = model.recommend(user_id=1)
    assert result["alpha"].eq(1).all()
    assert not result["is_new_movie"].any()
    assert result["reason"].eq("Based on patterns in your past ratings").all()


def test_tfidf_fits_only_training_items(hybrid_data):
    movies, ratings = hybrid_data
    model = ContentRecommender().fit(movies, fit_movie_ids=ratings["movieId"].unique())
    assert "unseenonlyword" not in model.vectorizer_.vocabulary_
    assert "genres_documentary" not in model.vectorizer_.vocabulary_
    assert model.movie_vectors_.shape[0] == 7  # The new movie still exists in the catalog.


def test_hybrid_reload_preserves_scores_explanations_and_history(tmp_path, hybrid_data):
    movies, ratings = hybrid_data
    model = HybridRecommender(backend="scipy").fit(ratings, movies)
    restored = HybridRecommender.load(model.save(tmp_path / "hybrid.joblib"))
    assert_frame_equal(model.recommend(user_id=1), restored.recommend(user_id=1))
    with pytest.raises(RuntimeError, match="calibration"):
        restored.predict_rating(1, 2)


def temporal_fixture() -> pd.DataFrame:
    """Tied timestamps and later-only movies expose ordering and fitting mistakes."""
    return pd.DataFrame([(uid, mid, float(4 + (uid + mid) % 2), stamp)
                         for uid in [1, 2, 3] for mid, stamp in enumerate([1, 1, 2, 2, 3, 4, 5, 6, 7, 8], start=1)],
                        columns=["userId", "movieId", "rating", "timestamp"])


def test_temporal_split_keeps_timestamp_groups_disjoint_and_ordered():
    ratings = temporal_fixture()
    split = temporal_split(ratings)
    assert len(split.train) + len(split.validation) + len(split.test) == len(ratings)
    pairs = [set(zip(frame.userId, frame.movieId)) for frame in [split.train, split.validation, split.test]]
    assert pairs[0].isdisjoint(pairs[1] | pairs[2]) and pairs[1].isdisjoint(pairs[2])
    for uid in [1, 2, 3]:
        a, b, c = [frame.loc[frame.userId == uid, "timestamp"] for frame in [split.train, split.validation, split.test]]
        assert a.max() < b.min() <= b.max() < c.min()
    with pytest.raises(ValueError, match="three distinct"):
        temporal_split(ratings.assign(timestamp=1))


def test_ranking_metric_arithmetic_and_short_lists():
    metrics = ranking_metrics([1, 8, 3], {1, 2, 3})
    assert metrics["precision_at_10"] == pytest.approx(2 / 10)
    assert metrics["recall_at_10"] == pytest.approx(2 / 3)
    assert metrics["ndcg_at_10"] == pytest.approx((1 + 1 / np.log2(4)) / (1 + 1 / np.log2(3) + 1 / np.log2(4)))
    assert ranking_metrics([], {1})["ndcg_at_10"] == 0
    with pytest.raises(ValueError, match="duplicate"):
        ranking_metrics([1, 1], {1})


def test_evaluator_rejects_training_pairs_as_holdout(hybrid_data):
    movies, ratings = hybrid_data
    model = HybridRecommender(backend="scipy").fit(ratings, movies)
    with pytest.raises(ValueError, match="overlap"):
        score_holdout(model, ratings.assign(timestamp=1), [0.5])


def test_evaluation_never_fits_test_ratings_or_calibrates_on_them(tmp_path, monkeypatch):
    ratings = temporal_fixture()
    split = temporal_split(ratings)
    movies = pd.DataFrame({"movieId": range(1, 11), "title": [f"Movie {i} (2000)" for i in range(1, 11)], "genres": ["Drama"] * 10})
    links = pd.DataFrame({"movieId": range(1, 11), "imdbId": [str(i) for i in range(1, 11)], "tmdbId": pd.Series([None] * 10, dtype="Int64")})
    tags = pd.DataFrame(columns=["userId", "movieId", "tag", "timestamp"])
    data = MovieLensData(ratings, movies, links, tags)
    prepared = tmp_path / "prepared"
    save_outputs(data, build_metadata(data, {}), prepared)
    fitted_pairs = []
    calibration_labels = []
    original_fit = HybridRecommender.fit
    original_calibration = IsotonicRegression.fit

    def tracked_fit(self, train_ratings, catalog):
        fitted_pairs.append(set(zip(train_ratings.userId, train_ratings.movieId)))
        return original_fit(self, train_ratings, catalog)

    def tracked_calibration(self, x, y, *args, **kwargs):
        calibration_labels.append(np.asarray(y))
        return original_calibration(self, x, y, *args, **kwargs)

    monkeypatch.setattr(HybridRecommender, "fit", tracked_fit)
    monkeypatch.setattr(IsotonicRegression, "fit", tracked_calibration)
    # Reproduce a Windows console: report Unicode must not break the completed run.
    console_bytes = io.BytesIO()
    console = io.TextIOWrapper(console_bytes, encoding="cp1252")
    with redirect_stdout(console):
        result = run_evaluation(prepared / "movies_metadata.csv", prepared / "ratings_clean.csv",
                                tmp_path / "report", tmp_path / "hybrid.joblib", backend="scipy")
    console.flush()
    assert b"Popularity" in console_bytes.getvalue()
    forbidden = set(zip(split.test.userId, split.test.movieId))
    assert len(fitted_pairs) == 2
    assert all(pairs.isdisjoint(forbidden) for pairs in fitted_pairs)
    assert fitted_pairs[0] == set(zip(split.train.userId, split.train.movieId))
    assert len(calibration_labels) == 2
    assert all(np.array_equal(values, split.validation.rating.to_numpy()) for values in calibration_labels)
    assert result["rmse"].notna().all()
    restored = HybridRecommender.load(tmp_path / "hybrid.joblib")
    assert 0.5 <= restored.predict_rating(1, 10) <= 5
    assert restored.popularity_.ranking_.rating_count.sum() == len(split.train) + len(split.validation)
    protocol = json.loads((tmp_path / "report" / "protocol.json").read_text())
    assert protocol["test_rows"] == len(split.test)
