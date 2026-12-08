import numpy as np
import pytest

from movie_recommender.collaborative import fit_collaborative
from movie_recommender.preprocess import clean_ratings


def test_auto_falls_back_for_binary_import_failure(monkeypatch, sample_data):
    def broken_import():
        raise ValueError("binary incompatibility")
    monkeypatch.setattr("movie_recommender.collaborative._load_surprise", broken_import)
    with pytest.warns(RuntimeWarning, match="TruncatedSVD"):
        model = fit_collaborative(clean_ratings(sample_data.ratings))
    assert model.backend == "scipy_truncated_svd"
    for user, movie in [(1, 1), (999, 1), (1, 999), (999, 999)]:
        assert 0.5 <= model.predict(user, movie) <= 5
    assert model.predict(999, 999) == pytest.approx((4 + 3.5 + 5) / 3)


def test_tiny_training_set_has_finite_cold_start_predictions(sample_data):
    train = clean_ratings(sample_data.ratings).iloc[:1]
    model = fit_collaborative(train, backend="scipy")
    assert np.isfinite(model.predict(1, 1))
    assert model.predict(999, 999) == 4


def test_duplicate_training_pairs_are_rejected(sample_data):
    with pytest.raises(ValueError, match="Deduplicate"):
        fit_collaborative(sample_data.ratings, backend="scipy")

