"""Content recommendations using sparse TF-IDF vectors and cosine similarity."""

from __future__ import annotations

import json
import re
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .model_utils import PersistableModel, rank_recommendations, validate_catalog, validate_id, validate_n
from .preprocess import clean_text

CONTENT_FIELDS = ("genres", "keywords", "director", "cast", "overview")


def _read_list(value: object, field: str) -> list[str]:
    """Read the JSON arrays written by Part 1, or accept native lists in memory."""
    if isinstance(value, list):
        items = value
    elif value is None or pd.isna(value) or value == "":
        return []
    elif isinstance(value, str):
        try:
            items = json.loads(value)
        except json.JSONDecodeError:
            raise ValueError(f"{field} must contain JSON arrays of strings") from None
    else:
        raise ValueError(f"{field} must contain JSON arrays or lists of strings")
    if not isinstance(items, list) or not all(isinstance(item, str) for item in items):
        raise ValueError(f"{field} must contain arrays of strings")
    return list(dict.fromkeys(clean_text(item) for item in items if clean_text(item)))


def build_content_text(movies: pd.DataFrame) -> pd.Series:
    """Combine the five requested fields into one text per movie.

    Names and phrases are single, field-prefixed tokens: for example,
    director_christopher_nolan. This prevents first names from creating false
    matches and keeps genre labels distinct from words appearing in a plot.
    Title, tags and rating statistics are deliberately not features here.
    """
    missing = set(CONTENT_FIELDS) - set(movies.columns)
    if missing:
        raise ValueError(f"Metadata is missing content columns: {sorted(missing)}")

    def combine(row: pd.Series) -> str:
        parts: list[str] = []
        for field in CONTENT_FIELDS[:-1]:
            items = _read_list(row[field], field)
            if field == "cast":
                items = items[:5]  # Part 1 already orders actors by billing position.
            for item in items:
                token = re.sub(r"[^\w]+", "_", item.lower()).strip("_")
                if token:
                    parts.append(f"{field}_{token}")
        parts.append(clean_text(row["overview"]).lower())
        return " ".join(part for part in parts if part)

    return movies.apply(combine, axis=1).rename("feature_text")


class ContentRecommender(PersistableModel):
    """Fit once, then score one movie or an averaged liked-movie profile on demand.

    Results contain movieId, title and cosine score. Only positive-similarity
    candidates are returned, so results may contain fewer than n movies.
    """

    def __init__(self, max_features: int = 30_000) -> None:
        if max_features < 1:
            raise ValueError("max_features must be positive")
        self.max_features = max_features

    def fit(
        self, movies: pd.DataFrame, fit_movie_ids: Iterable[int] | None = None,
    ) -> ContentRecommender:
        """Learn TF-IDF on training items, then transform the complete known catalog.

        fit_movie_ids restricts vocabulary/IDF fitting during evaluation. Other
        catalog items remain recommendable through the already fitted transform.
        """
        self._is_fitted = False
        metadata = validate_catalog(movies)
        self.movies_ = metadata[["movieId", "title"]].copy()
        self.feature_text_ = build_content_text(metadata)
        self.movie_index_ = {int(movie_id): index for index, movie_id in enumerate(metadata["movieId"])}
        self.vectorizer_ = TfidfVectorizer(
            stop_words="english", max_features=self.max_features, norm="l2", dtype=np.float64,
        )
        try:
            fit_text = self.feature_text_
            if fit_movie_ids is not None:
                fit_ids = {validate_id(movie_id) for movie_id in fit_movie_ids}
                if not fit_ids or not fit_ids.issubset(self.movie_index_):
                    raise ValueError("fit_movie_ids must be a nonempty subset of the catalog")
                fit_text = self.feature_text_.loc[metadata["movieId"].isin(fit_ids)]
            self.vectorizer_.fit(fit_text)
            self.movie_vectors_ = self.vectorizer_.transform(self.feature_text_).tocsr()
        except ValueError as error:
            if "empty vocabulary" in str(error):
                raise ValueError("No usable content: populate genres or TMDB text before fitting.") from None
            raise
        self._is_fitted = True
        return self

    def get_similar_movies(self, movie_id: int, n: int = 10) -> pd.DataFrame:
        """Return up to n similar movies, excluding the seed; unknown IDs raise KeyError."""
        return self.get_profile_recommendations([movie_id], n=n)

    def get_profile_recommendations(
        self, liked_movie_ids: Iterable[int], n: int = 10,
    ) -> pd.DataFrame:
        """Average unique liked movies' vectors, then rank by cosine similarity.

        Every liked movie is excluded from results. Empty profiles, unknown IDs
        and profiles with no usable content raise explicit errors instead of
        returning arbitrary recommendations. Repeated IDs get no extra weight.
        """
        self._check_fitted()
        validate_n(n)
        liked = sorted({validate_id(value) for value in liked_movie_ids})
        if not liked:
            raise ValueError("Provide at least one liked movie ID")
        unknown = [movie_id for movie_id in liked if movie_id not in self.movie_index_]
        if unknown:
            raise KeyError(f"Movie IDs are not in the fitted catalog: {unknown}")
        rows = [self.movie_index_[movie_id] for movie_id in liked]
        # Sparse weights compute the arithmetic mean without densifying the catalog.
        weights = csr_matrix(np.full((1, len(rows)), 1 / len(rows)))
        profile = weights @ self.movie_vectors_[rows]
        if profile.nnz == 0:
            raise ValueError("The liked movies have no usable content features")
        # Only an N-element score vector is materialized, never an N-by-N matrix.
        scores = cosine_similarity(profile, self.movie_vectors_).ravel()
        candidates = self.movies_.assign(score=np.clip(scores, 0.0, 1.0))
        return rank_recommendations(candidates.loc[candidates["score"] > 0], n, liked)
