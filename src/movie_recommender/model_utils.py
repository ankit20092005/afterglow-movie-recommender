"""Small shared helpers for validation, deterministic rankings and model storage."""

from __future__ import annotations

from numbers import Integral
from pathlib import Path
from typing import Iterable, TypeVar

import joblib
import numpy as np
import pandas as pd

ModelT = TypeVar("ModelT", bound="PersistableModel")


def validate_id(value: int, name: str = "movie_id") -> int:
    """Accept integer IDs without silently truncating floats such as 1.9."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def validate_n(n: int) -> None:
    """Zero recommendations is allowed; negative or fractional counts are not."""
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 0:
        raise ValueError("n must be a nonnegative integer")


def validate_catalog(movies: pd.DataFrame) -> pd.DataFrame:
    """Return an independent, ID-sorted catalog with one row per movie."""
    if not {"movieId", "title"}.issubset(movies.columns) or movies.empty:
        raise ValueError("Supply a nonempty catalog with movieId and title columns")
    if movies["movieId"].isna().any() or movies["movieId"].duplicated().any():
        raise ValueError("Catalog movieId values must be non-null and unique")
    if not pd.api.types.is_integer_dtype(movies["movieId"]) or (movies["movieId"] < 1).any():
        raise ValueError("Catalog movieId values must be positive integers")
    result = movies.copy().sort_values("movieId").reset_index(drop=True)
    result["title"] = result["title"].fillna("").astype(str)
    return result


def validate_ratings(ratings: pd.DataFrame) -> None:
    """Require observed ratings, valid IDs and exactly one observation per pair."""
    required = ["userId", "movieId", "rating"]
    if not set(required).issubset(ratings.columns) or ratings.empty:
        raise ValueError("Supply nonempty training ratings with userId, movieId and rating")
    if ratings[required].isna().any().any():
        raise ValueError("Training ratings need non-null IDs and scores")
    for column in ("userId", "movieId"):
        if not pd.api.types.is_integer_dtype(ratings[column]) or (ratings[column] < 1).any():
            raise ValueError(f"{column} must contain positive integer IDs")
    if not pd.api.types.is_numeric_dtype(ratings["rating"]) or not ratings["rating"].between(0.5, 5).all():
        raise ValueError("Training scores must be numbers from 0.5 to 5.0")
    if ratings.duplicated(["userId", "movieId"]).any():
        raise ValueError("Deduplicate user/movie pairs before training")


def rank_recommendations(
    candidates: pd.DataFrame, n: int, exclude_ids: Iterable[int] = (),
) -> pd.DataFrame:
    """Rank highest score first, break ties by ID and return up to n unseen rows."""
    validate_n(n)
    result = candidates.loc[~candidates["movieId"].isin(set(exclude_ids))].copy()
    if not np.isfinite(result["score"].to_numpy(dtype=float)).all():
        raise ValueError("Recommendation scores must be finite")
    return result.sort_values(["score", "movieId"], ascending=[False, True]).head(n).reset_index(drop=True)


class PersistableModel:
    """Shared save/load API; load only trusted joblib files from a compatible environment."""

    _is_fitted: bool = False

    def _check_fitted(self) -> None:
        if not self._is_fitted:
            raise RuntimeError("Model is not fitted. Call fit(...) first.")

    def save(self, path: str | Path) -> Path:
        """Save the complete fitted object, including feature and ID mappings."""
        self._check_fitted()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        joblib.dump({"artifact_version": 1, "model": self}, temporary, compress=3)
        temporary.replace(target)
        return target

    @classmethod
    def load(cls: type[ModelT], path: str | Path) -> ModelT:
        """Load a trusted fitted artifact and reject a different model class/version."""
        artifact = joblib.load(path)
        if not isinstance(artifact, dict) or artifact.get("artifact_version") != 1:
            raise ValueError("Unsupported model artifact format")
        model = artifact.get("model")
        if not isinstance(model, cls):
            raise TypeError(f"Expected an artifact containing {cls.__name__}")
        model._check_fitted()
        return model
