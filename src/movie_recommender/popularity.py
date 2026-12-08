"""IMDb-style weighted-rating baseline computed only from supplied ratings."""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

from .model_utils import PersistableModel, rank_recommendations, validate_catalog, validate_id, validate_ratings


class PopularityRecommender(PersistableModel):
    """Rank movies by WR = v/(v+m) * R + m/(v+m) * C.

    R is a movie's mean, v its rating count, and C the mean of all supplied
    rating observations. m is the minimum-vote threshold and shrinkage strength.
    By default m is the 90th percentile of positive movie counts in training data.
    """

    def __init__(self, min_votes: float | None = None, vote_quantile: float = 0.9) -> None:
        if min_votes is not None and (not np.isfinite(min_votes) or min_votes <= 0):
            raise ValueError("min_votes must be finite and positive")
        if not 0 <= vote_quantile <= 1:
            raise ValueError("vote_quantile must be between 0 and 1")
        self.min_votes = min_votes
        self.vote_quantile = vote_quantile

    def fit(self, ratings: pd.DataFrame, movies: pd.DataFrame) -> PopularityRecommender:
        """Calculate training-only counts/means; ignore metadata's precomputed statistics."""
        self._is_fitted = False
        validate_ratings(ratings)
        catalog = validate_catalog(movies)[["movieId", "title"]]
        if not ratings["movieId"].isin(catalog["movieId"]).all():
            raise ValueError("Training ratings contain movies absent from the catalog")
        stats = ratings.groupby("movieId")["rating"].agg(rating_count="size", rating_mean="mean")
        self.global_mean_ = float(ratings["rating"].mean())
        self.min_votes_ = float(self.min_votes if self.min_votes is not None else stats["rating_count"].quantile(self.vote_quantile))
        ranking = catalog.merge(stats, on="movieId", how="left", validate="one_to_one")
        ranking["rating_count"] = ranking["rating_count"].fillna(0).astype(int)
        v = ranking["rating_count"]
        r = ranking["rating_mean"].fillna(self.global_mean_)
        m, c = self.min_votes_, self.global_mean_
        ranking["score"] = (v * r + m * c) / (v + m)
        self.ranking_ = ranking[["movieId", "title", "score", "rating_count", "rating_mean"]]
        self._is_fitted = True
        return self

    def recommend(
        self, n: int = 10, exclude_movie_ids: Iterable[int] = (), eligible_only: bool = True,
    ) -> pd.DataFrame:
        """Return top weighted ratings, optionally excluding seen/liked movies.

        By default only movies with v >= m qualify, like a minimum-vote chart.
        Set eligible_only=False to rank the entire catalog with shrinkage alone;
        unrated movies then receive C, while their rating_mean remains missing.
        """
        self._check_fitted()
        excluded = {validate_id(value) for value in exclude_movie_ids}
        candidates = self.ranking_
        if eligible_only:
            candidates = candidates.loc[candidates["rating_count"] >= self.min_votes_]
        return rank_recommendations(candidates, n, excluded)
