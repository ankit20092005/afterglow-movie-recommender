"""Optional collaborative baseline; choose Surprise or a SciPy-backed sparse SVD.

Train only on a training split. The fallback approximates a centered sparse
matrix; it is not mathematically identical to Surprise's observed-rating SVD.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD

from .model_utils import (
    PersistableModel, rank_recommendations, validate_catalog, validate_id,
    validate_n, validate_ratings,
)


class SparseSVD:
    """A sparse residual-factorization fallback with regularized user/item biases."""

    backend = "scipy_truncated_svd"

    def __init__(self, n_factors: int = 50, random_state: int = 42) -> None:
        self.n_factors = n_factors
        self.random_state = random_state

    def fit(self, ratings: pd.DataFrame) -> SparseSVD:
        """Fit user/item factors to supplied training observations only."""
        validate_ratings(ratings)
        users = pd.Index(sorted(ratings["userId"].unique()))
        movies = pd.Index(sorted(ratings["movieId"].unique()))
        self.user_index = {value: index for index, value in enumerate(users)}
        self.movie_index = {value: index for index, value in enumerate(movies)}
        row = ratings["userId"].map(self.user_index).to_numpy()
        col = ratings["movieId"].map(self.movie_index).to_numpy()
        values = ratings["rating"].to_numpy(dtype=float)
        self.global_mean = values.mean()
        # Regularization shrinks unreliable user/item biases towards the global mean.
        self.user_bias = np.bincount(row, weights=values - self.global_mean) / (np.bincount(row) + 10)
        residual = values - self.global_mean - self.user_bias[row]
        self.movie_bias = np.bincount(col, weights=residual) / (np.bincount(col) + 10)
        residual -= self.movie_bias[col]
        matrix = csr_matrix((residual, (row, col)), shape=(len(users), len(movies)))
        rank = min(self.n_factors, min(matrix.shape) - 1)
        self.user_factors = self.movie_factors = None
        if rank > 0 and np.any(residual != 0):
            svd = TruncatedSVD(n_components=rank, random_state=self.random_state)
            self.user_factors = svd.fit_transform(matrix)
            self.movie_factors = svd.components_.T
        return self

    def predict(self, user_id: int, movie_id: int) -> float:
        """Predict on the 0.5–5 scale, falling back to biases for unseen IDs."""
        if not hasattr(self, "global_mean"):
            raise RuntimeError("Model is not fitted. Call fit(...) first.")
        user = self.user_index.get(user_id)
        movie = self.movie_index.get(movie_id)
        score = self.global_mean
        if user is not None:
            score += self.user_bias[user]
        if movie is not None:
            score += self.movie_bias[movie]
        if user is not None and movie is not None and self.user_factors is not None:
            score += self.user_factors[user] @ self.movie_factors[movie]
        return float(np.clip(score, 0.5, 5.0))


class SurpriseSVD:
    """Adapt Surprise's Prediction object to the shared numeric prediction API."""

    backend = "surprise_svd"

    def __init__(self, model: Any) -> None:
        self.model = model

    def predict(self, user_id: int, movie_id: int) -> float:
        """Return Surprise's clipped estimate, including its unknown-ID fallback."""
        return float(self.model.predict(int(user_id), int(movie_id)).est)


def _load_surprise() -> tuple[Any, Any, Any]:
    """Import lazily so the project remains usable without a working Surprise build."""
    from surprise import Dataset, Reader, SVD
    return Dataset, Reader, SVD


def fit_collaborative(
    ratings: pd.DataFrame, backend: str = "auto", n_factors: int = 50, random_state: int = 42,
) -> SparseSVD | SurpriseSVD:
    """Both backends expose .backend and .predict(user_id, movie_id) -> float."""
    if backend not in {"auto", "surprise", "scipy"}:
        raise ValueError("backend must be auto, surprise, or scipy")
    validate_n(n_factors)
    if n_factors < 1:
        raise ValueError("n_factors must be at least 1")
    validate_ratings(ratings)
    required = ["userId", "movieId", "rating"]
    if backend != "scipy":
        try:
            Dataset, Reader, SVD = _load_surprise()
        except (ImportError, ValueError, OSError):
            if backend == "surprise":
                raise RuntimeError("Surprise is unavailable. Install requirements-surprise.txt or use backend='scipy'.") from None
            warnings.warn("Surprise is unavailable; using SciPy sparse matrix + TruncatedSVD.", RuntimeWarning, stacklevel=2)
        else:
            training = Dataset.load_from_df(ratings[required], Reader(rating_scale=(0.5, 5.0)))
            model = SVD(n_factors=n_factors, random_state=random_state)
            model.fit(training.build_full_trainset())
            return SurpriseSVD(model)
    return SparseSVD(n_factors, random_state).fit(ratings)


class CollaborativeRecommender(PersistableModel):
    """Reusable SVD recommender with catalog ranking and seen-movie exclusion.

    Known user/movie factors personalize scores. For unseen IDs, predictions
    fall back to the backend's available biases/global mean. Recommendation
    candidates come from the supplied catalog, including unrated movies.
    """

    def __init__(self, backend: str = "auto", n_factors: int = 50, random_state: int = 42) -> None:
        self.backend = backend
        self.n_factors = n_factors
        self.random_state = random_state

    def fit(
        self, ratings: pd.DataFrame, movies: pd.DataFrame | None = None,
    ) -> CollaborativeRecommender:
        """Fit on training ratings and record every rated movie as already watched.

        Pass movies for readable titles and the complete candidate catalog.
        Without it, only training movie IDs are candidates, with generic titles.
        """
        self._is_fitted = False
        validate_ratings(ratings)
        if movies is None:
            ids = sorted(ratings["movieId"].unique())
            movies = pd.DataFrame({"movieId": ids, "title": [f"Movie {movie_id}" for movie_id in ids]})
        catalog = validate_catalog(movies)[["movieId", "title"]]
        if not ratings["movieId"].isin(catalog["movieId"]).all():
            raise ValueError("Training ratings contain movies absent from the catalog")
        self.model_ = fit_collaborative(ratings, self.backend, self.n_factors, self.random_state)
        self.backend_ = self.model_.backend
        self.movies_ = catalog
        self.seen_movies_ = {
            int(user_id): frozenset(int(movie_id) for movie_id in group["movieId"])
            for user_id, group in ratings.groupby("userId")
        }
        self._is_fitted = True
        return self

    def predict_rating(self, user_id: int, movie_id: int) -> float:
        """Predict one rating, including for valid IDs unseen during training."""
        self._check_fitted()
        return self.model_.predict(validate_id(user_id, "user_id"), validate_id(movie_id))

    def get_watched_movies(self, user_id: int) -> frozenset[int]:
        """Return the user's training-history IDs; an unknown user has empty history."""
        self._check_fitted()
        return self.seen_movies_.get(validate_id(user_id, "user_id"), frozenset())

    def recommend_for_user(self, user_id: int, n: int = 10) -> pd.DataFrame:
        """Rank unseen catalog movies by predicted rating; return movieId/title/score.

        All observed training ratings count as watched, regardless of rating value.
        An unknown user receives the backend's nonpersonalized fallback scores.
        """
        self._check_fitted()
        validate_n(n)
        user_id = validate_id(user_id, "user_id")
        seen = self.get_watched_movies(user_id)
        candidates = self.movies_.loc[~self.movies_["movieId"].isin(seen)].copy()
        if n == 0:
            return candidates.iloc[:0].assign(score=pd.Series(dtype=float)).reset_index(drop=True)
        candidates["score"] = [self.model_.predict(user_id, int(movie_id)) for movie_id in candidates["movieId"]]
        return rank_recommendations(candidates, n)
