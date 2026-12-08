"""Adaptive blending, content-only cold starts and history-based explanations."""

from __future__ import annotations

from functools import lru_cache
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

from .collaborative import CollaborativeRecommender
from .config import MODELS_DIR
from .content import ContentRecommender
from .model_utils import PersistableModel, validate_id, validate_n, validate_ratings
from .popularity import PopularityRecommender


class OnboardingRequired(ValueError):
    """A UI should present a favorite-movie picker when it receives this error."""


def normalize_ratings(ratings: np.ndarray) -> np.ndarray:
    """Use the fixed 0.5–5 scale, never test-data or candidate-set min/max values."""
    return np.clip((np.asarray(ratings, dtype=float) - 0.5) / 4.5, 0.0, 1.0)


class HybridRecommender(PersistableModel):
    """Blend SVD and profile cosine scores; alpha increases with training history.

    alpha(user) = alpha_max * count / (count + history_scale).
    Unrated candidate movies and new users always use content alone. Existing
    users with no usable positive-content profile use SVD for rated candidates.
    """

    def __init__(
        self, alpha_max: float = 0.8, history_scale: float = 50.0,
        like_threshold: float = 4.0, backend: str = "auto",
        n_factors: int = 50, random_state: int = 42,
    ) -> None:
        if not 0 <= alpha_max <= 1:
            raise ValueError("alpha_max must be between 0 and 1")
        if not np.isfinite(history_scale) or history_scale <= 0:
            raise ValueError("history_scale must be finite and positive")
        if not 0.5 <= like_threshold <= 5:
            raise ValueError("like_threshold must be on the 0.5–5 scale")
        self.alpha_max = alpha_max
        self.history_scale = history_scale
        self.like_threshold = like_threshold
        self.backend = backend
        self.n_factors = n_factors
        self.random_state = random_state

    def fit(self, ratings: pd.DataFrame, movies: pd.DataFrame) -> HybridRecommender:
        """Fit exclusively on supplied ratings; metadata statistics/tags are ignored."""
        self._is_fitted = False
        validate_ratings(ratings)
        self.content_ = ContentRecommender().fit(movies, fit_movie_ids=ratings["movieId"].unique())
        self.collaborative_ = CollaborativeRecommender(self.backend, self.n_factors, self.random_state).fit(ratings, movies)
        self.popularity_ = PopularityRecommender().fit(ratings, movies)
        self.movies_ = self.content_.movies_
        self.movie_ids_ = self.movies_["movieId"].to_numpy(dtype=int)
        self.movie_index_ = self.content_.movie_index_
        self.item_counts_ = ratings.groupby("movieId").size().reindex(self.movie_ids_, fill_value=0).to_numpy()
        self.user_counts_ = {int(uid): int(count) for uid, count in ratings.groupby("userId").size().items()}
        self.liked_by_user_ = {
            int(uid): sorted(int(mid) for mid in group.loc[group["rating"] >= self.like_threshold, "movieId"])
            for uid, group in ratings.groupby("userId")
        }
        self.rating_calibrators_: dict[str, object] = {}
        self._is_fitted = True
        return self

    def user_alpha(self, user_id: int | None, alpha_max: float | None = None) -> float:
        """Return an adaptive weight based only on the user's fitted history size."""
        self._check_fitted()
        ceiling = self.alpha_max if alpha_max is None else alpha_max
        if not 0 <= ceiling <= 1:
            raise ValueError("alpha_max must be between 0 and 1")
        count = self.user_counts_.get(user_id, 0)
        return float(ceiling * count / (count + self.history_scale))

    def _profile_ids(
        self, user_id: int | None, liked_movie_ids: Iterable[int] | None, require_onboarding: bool,
    ) -> list[int]:
        """Explicit favorites override inferred likes; unknown users need 3–5 favorites."""
        new_user = user_id not in self.user_counts_
        if liked_movie_ids is None:
            liked = self.liked_by_user_.get(user_id, [])
        else:
            liked = sorted({validate_id(mid) for mid in liked_movie_ids})
        if new_user and require_onboarding and not 3 <= len(liked) <= 5:
            raise OnboardingRequired("Choose 3–5 distinct favorite movies, then pass their IDs as liked_movie_ids.")
        unknown = set(liked) - self.movie_index_.keys()
        if unknown:
            raise KeyError(f"Favorite movies are not in the catalog: {sorted(unknown)}")
        return liked

    def score_components(
        self, user_id: int | None = None, liked_movie_ids: Iterable[int] | None = None,
        require_onboarding: bool = True,
    ) -> dict[str, object]:
        """Return aligned full-catalog arrays; this does not consult evaluation labels."""
        self._check_fitted()
        if user_id is not None:
            user_id = validate_id(user_id, "user_id")
        liked = self._profile_ids(user_id, liked_movie_ids, require_onboarding)
        content = np.zeros(len(self.movie_ids_), dtype=float)
        has_profile = False
        if liked:
            rows = [self.movie_index_[mid] for mid in liked]
            profile = csr_matrix(np.full((1, len(rows)), 1 / len(rows))) @ self.content_.movie_vectors_[rows]
            has_profile = profile.nnz > 0
            if has_profile:
                content = np.clip(cosine_similarity(profile, self.content_.movie_vectors_).ravel(), 0, 1)
        new_user = user_id not in self.user_counts_
        if new_user and require_onboarding and not has_profile:
            raise OnboardingRequired("Those favorites have no usable metadata. Choose 3–5 movies with genre or plot information.")
        # A cold user never calls the collaborative backend.
        predictions = np.zeros(len(self.movie_ids_))
        if not new_user:
            predictions = np.array([self.collaborative_.predict_rating(user_id, int(mid)) for mid in self.movie_ids_])
        return {"content": content, "collaborative": normalize_ratings(predictions),
                "svd_ratings": predictions, "liked": liked, "has_profile": has_profile,
                "new_user": new_user}

    def blend_components(
        self, user_id: int | None, components: dict[str, object], alpha_max: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return final scores and the per-candidate effective alpha (zero for new movies)."""
        alpha = np.full(len(self.movie_ids_), self.user_alpha(user_id, alpha_max))
        if not components["has_profile"] and not components["new_user"]:
            alpha[:] = 1.0  # No positive content signal: use CF for known items.
        alpha[self.item_counts_ == 0] = 0.0
        if components["new_user"]:
            alpha[:] = 0.0
        scores = alpha * components["collaborative"] + (1 - alpha) * components["content"]
        return np.asarray(scores), alpha

    def recommend(
        self, user_id: int | None = None, liked_movie_ids: Iterable[int] | None = None, n: int = 10,
    ) -> pd.DataFrame:
        """Recommend unseen movies with score components and a truthful content explanation.

        New users must supply 3–5 favorites. The reason references the most
        similar positive-history movie; if there is no shared content, it says
        collaborative patterns rather than inventing a similarity explanation.
        """
        validate_n(n)
        components = self.score_components(user_id, liked_movie_ids)
        scores, alpha = self.blend_components(user_id, components)
        seen = self.collaborative_.seen_movies_.get(user_id, frozenset())
        excluded = set(seen) | set(components["liked"])
        candidates = np.flatnonzero(~np.isin(self.movie_ids_, list(excluded)) & (scores > 0))
        chosen = candidates[np.lexsort((self.movie_ids_[candidates], -scores[candidates]))[:n]]
        result = self.movies_.iloc[chosen].copy().reset_index(drop=True)
        result["score"] = scores[chosen]
        result["collaborative_score"] = components["collaborative"][chosen]
        result["content_score"] = components["content"][chosen]
        result["alpha"] = alpha[chosen]
        result["is_new_movie"] = self.item_counts_[chosen] == 0
        reasons: list[str] = []
        sources: list[int | None] = []
        liked = components["liked"]
        similarities = None
        if liked and len(chosen):
            rows = [self.movie_index_[mid] for mid in liked]
            similarities = cosine_similarity(self.content_.movie_vectors_[chosen], self.content_.movie_vectors_[rows])
        for index in range(len(chosen)):
            if similarities is not None and similarities[index].max() > 0:
                source = liked[int(np.argmax(similarities[index]))]
                title = self.movies_.iloc[self.movie_index_[source]]["title"]
                reasons.append(f"Because you liked {title}")
                sources.append(source)
            else:
                reasons.append("Based on patterns in your past ratings")
                sources.append(None)
        result["reason"] = reasons
        result["source_movie_id"] = pd.array(sources, dtype="Int64")
        return result

    def predict_rating(self, user_id: int, movie_id: int) -> float:
        """Map the ranking score to a rating using a validation-fitted calibration."""
        self._check_fitted()
        if "Hybrid" not in self.rating_calibrators_:
            raise RuntimeError("Run evaluation to fit the score-to-rating calibration first.")
        movie_id = validate_id(movie_id)
        if movie_id not in self.movie_index_:
            raise KeyError(movie_id)
        parts = self.score_components(user_id)
        scores, _ = self.blend_components(user_id, parts)
        return float(self.rating_calibrators_["Hybrid"].predict([scores[self.movie_index_[movie_id]]])[0])


@lru_cache(maxsize=1)
def _load_default_model(modified_time: int) -> HybridRecommender:
    """Reload the local model after an evaluation/training run replaces its file."""
    return HybridRecommender.load(MODELS_DIR / "hybrid.joblib")


def recommend(
    user_id: int | None = None, liked_movie_ids: Iterable[int] | None = None, n: int = 10,
) -> pd.DataFrame:
    """Convenience API backed by models/hybrid.joblib; run evaluation once to create it."""
    path = MODELS_DIR / "hybrid.joblib"
    if not path.exists():
        raise FileNotFoundError("Train/evaluate first: python -m movie_recommender.evaluate")
    return _load_default_model(path.stat().st_mtime_ns).recommend(user_id, liked_movie_ids, n)
