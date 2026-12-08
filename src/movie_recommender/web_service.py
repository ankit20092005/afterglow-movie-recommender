"""Serving adapter: immutable trained models plus isolated visitor feedback."""

from __future__ import annotations

import json
import re
import sqlite3
import time
import unicodedata
from dataclasses import dataclass
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from uuid import uuid4
from typing import Iterator

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

from .hybrid import HybridRecommender, OnboardingRequired
from .preprocess import load_metadata
from .regional_catalog import CINEMAS


class ServiceError(ValueError):
    """An expected problem with a safe, user-facing message."""

    def __init__(self, status: int, code: str, message: str) -> None:
        self.status, self.code, self.message = status, code, message
        super().__init__(message)


@dataclass
class Visitor:
    token: str
    user_id: int | None
    favorites: list[int]
    genres: list[str]
    ratings: dict[int, int]
    cinema: str = "all"


class SessionStore:
    """SQLite transactions isolate browser sessions and survive API restarts.

    Connections are short lived and local to each operation, so FastAPI worker
    threads never share a SQLite connection. No MovieLens training data is edited.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS visitors (
                    token TEXT PRIMARY KEY, user_id INTEGER, favorites TEXT NOT NULL,
                    genres TEXT NOT NULL, updated REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS visitor_ratings (
                    token TEXT NOT NULL REFERENCES visitors(token), movie_id INTEGER NOT NULL,
                    rating INTEGER NOT NULL CHECK(rating BETWEEN 1 AND 5), updated REAL NOT NULL,
                    PRIMARY KEY(token, movie_id)
                );
            """)
            # Add a preference column without discarding existing visitors/ratings.
            columns = {row[1] for row in db.execute("PRAGMA table_info(visitors)")}
            if "cinema" not in columns:
                db.execute("ALTER TABLE visitors ADD COLUMN cinema TEXT NOT NULL DEFAULT 'all'")

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Open a thread-local connection with FK checks and a bounded busy wait."""
        db = sqlite3.connect(self.path, timeout=15)
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def get(self, token: str) -> Visitor:
        """Read one visitor; possession of its random token identifies this local session."""
        with self.connect() as db:
            row = db.execute("SELECT user_id, favorites, genres, cinema FROM visitors WHERE token=?", (token,)).fetchone()
            if row is None:
                raise ServiceError(404, "session_not_found", "Let's choose your favorites again to refresh your picks.")
            ratings = dict(db.execute("SELECT movie_id, rating FROM visitor_ratings WHERE token=? ORDER BY updated", (token,)).fetchall())
        return Visitor(token, row[0], json.loads(row[1]), json.loads(row[2]), ratings, row[3])

    def create(self, user_id: int | None, favorites: list[int], genres: list[str], cinema: str = "all") -> Visitor:
        """Issue an unpredictable anonymous session token."""
        token = str(uuid4())
        with self.connect() as db:
            db.execute("INSERT INTO visitors (token,user_id,favorites,genres,updated,cinema) VALUES (?,?,?,?,?,?)", (token, user_id, json.dumps(favorites), json.dumps(genres), time.time(), cinema))
        return self.get(token)

    def preferences(self, token: str, favorites: list[int], genres: list[str], cinema: str = "all") -> Visitor:
        """Update only preference columns; concurrent ratings are preserved."""
        with self.connect() as db:
            db.execute("UPDATE visitors SET favorites=?,genres=?,updated=?,cinema=? WHERE token=?", (json.dumps(favorites), json.dumps(genres), time.time(), cinema, token))
        return self.get(token)

    def rate(self, token: str, movie_id: int, rating: int) -> Visitor:
        """Upsert a rating: re-rating replaces feedback instead of duplicating it."""
        self.get(token)
        with self.connect() as db:
            db.execute("INSERT INTO visitor_ratings VALUES (?,?,?,?) ON CONFLICT(token,movie_id) DO UPDATE SET rating=excluded.rating,updated=excluded.updated", (token, movie_id, rating, time.time()))
        return self.get(token)


class MovieService:
    """One catalog/model instance per API process; visitor state stays separate."""

    def __init__(self, metadata_path: Path, model_path: Path, session_path: Path) -> None:
        self.model = HybridRecommender.load(model_path)
        metadata = load_metadata(metadata_path).set_index("movieId")
        missing = set(self.model.movie_ids_) - set(metadata.index)
        if missing:
            raise ValueError("Catalog and model do not match; rebuild the model before serving.")
        self.catalog: dict[int, dict] = {}
        for mid, row in metadata.loc[self.model.movie_ids_].iterrows():
            self.catalog[int(mid)] = {
                "movie_id": int(mid), "title": re.sub(r"^(.+), (The|A|An)$", r"\2 \1", row.get("clean_title") or row["title"]),
                "year": None if pd.isna(row["year"]) else int(row["year"]),
                "genres": json.loads(row["genres"]), "overview": row["overview"],
                "cast": json.loads(row["cast"]), "directors": json.loads(row["director"]),
                "poster_path": row["poster_path"],
                "cinema": row.get("cinema", ""),
                "language": {"hi": "Hindi", "bn": "Bengali"}.get(row.get("original_language", ""), ""),
                "aliases": json.loads(row.get("aliases", "[]")),
                "source_url": row.get("source_url", ""),
            }
        self.genres = sorted({genre for movie in self.catalog.values() for genre in movie["genres"]})
        self.store = SessionStore(session_path)
        self.popularity = self.model.popularity_.ranking_.set_index("movieId").loc[self.model.movie_ids_, "score"].to_numpy()
        self.pop_by_id = dict(zip(self.model.movie_ids_, self.popularity))

    def require_movie(self, movie_id: int) -> dict:
        """Return catalog details or a safe missing-movie response."""
        if movie_id not in self.catalog:
            raise ServiceError(404, "movie_not_found", "We couldn't find that movie. Try another title.")
        return self.catalog[movie_id]

    def search(self, query: str, limit: int = 12, offset: int = 0, cinema: str = "all") -> tuple[int, list[dict]]:
        """Literal case-insensitive title search, with popular/exact matches first."""
        if cinema not in CINEMAS:
            raise ServiceError(422, "unknown_cinema", "Choose a cinema from the list.")
        query = unicodedata.normalize("NFKC", query).strip().casefold()
        words = re.findall(r"\w+", query)
        def matches_title(movie: dict) -> bool:
            titles = [unicodedata.normalize("NFKC", title).casefold() for title in [movie["title"], *movie["aliases"]]]
            return any(query in title or (words and all(word in title for word in words)) for title in titles)
        matches = [movie for movie in self.catalog.values()
                   if (cinema == "all" or movie["cinema"] == cinema) and matches_title(movie)]
        matches.sort(key=lambda movie: (
            movie["title"].casefold() != query if query else False,
            not movie["title"].casefold().startswith(query),
            -self.pop_by_id[movie["movie_id"]], movie["movie_id"],
        ))
        return len(matches), matches[offset:offset + limit]

    def prepare_visitor(
        self, token: str | None, user_id: int | None, favorites: list[int] | None,
        genres: list[str] | None, cinema: str | None = None,
    ) -> Visitor:
        """Validate onboarding before creating or updating a visitor profile."""
        previous = self.store.get(token) if token else None
        selected_cinema = cinema if cinema is not None else (previous.cinema if previous else "all")
        if selected_cinema not in CINEMAS:
            raise ServiceError(422, "unknown_cinema", "Choose a cinema from the list.")
        if previous and user_id is not None and user_id != previous.user_id:
            raise ServiceError(409, "different_profile", "Start a fresh profile to switch viewers.")
        uid = previous.user_id if previous else user_id
        selected = list(dict.fromkeys(favorites)) if favorites is not None else (previous.favorites if previous else [])
        if favorites is not None and len(selected) != len(favorites):
            raise ServiceError(422, "duplicate_favorites", "Choose different movies for your favorites.")
        selected_genres = list(dict.fromkeys(genres)) if genres is not None else (previous.genres if previous else [])
        for mid in selected:
            self.require_movie(mid)
        if any(genre not in self.genres for genre in selected_genres):
            raise ServiceError(422, "unknown_genre", "Please choose genres from the list.")
        if uid not in self.model.user_counts_ and not 3 <= len(selected) <= 5:
            raise ServiceError(422, "favorites_required", "Pick 3 to 5 favorite movies to find your next watch.")
        if selected:
            rows = [self.model.movie_index_[mid] for mid in selected]
            if self.model.content_.movie_vectors_[rows].nnz == 0:
                raise ServiceError(422, "favorites_unavailable", "We need a little more information about those films. Try a few different favorites.")
        if previous:
            return self.store.preferences(previous.token, selected, selected_genres, selected_cinema)
        return self.store.create(uid, selected, selected_genres, selected_cinema)

    @lru_cache(maxsize=64)
    def _baseline_components(self, user_id: int | None) -> dict:
        """Cache only immutable fitted-user SVD scores, never visitor feedback."""
        return self.model.score_components(user_id, liked_movie_ids=[], require_onboarding=False)

    def profile(self, visitor: Visitor) -> tuple[dict, list[int], set[int]]:
        """Apply feedback to a fresh content profile without mutating shared model state.

        Four/five stars add a movie with weights one/two. One to three stars
        remove it from the positive profile. Every rated movie becomes watched.
        The trained SVD factors are unchanged; online feedback updates content.
        """
        originals = visitor.favorites or self.model.liked_by_user_.get(visitor.user_id, [])
        weights = {mid: 1.0 for mid in originals}
        for mid, rating in visitor.ratings.items():
            if rating >= 4:
                weights[mid] = float(rating - 3)
            else:
                weights.pop(mid, None)
        likes = sorted(weights)
        parts = self._baseline_components(visitor.user_id).copy()
        parts["content"] = np.zeros(len(self.model.movie_ids_))
        parts["has_profile"] = False
        if likes:
            rows = [self.model.movie_index_[mid] for mid in likes]
            values = np.array([weights[mid] for mid in likes], dtype=float)
            vector = csr_matrix((values / values.sum()).reshape(1, -1)) @ self.model.content_.movie_vectors_[rows]
            parts["has_profile"] = vector.nnz > 0
            if parts["has_profile"]:
                parts["content"] = np.clip(cosine_similarity(vector, self.model.content_.movie_vectors_).ravel(), 0, 1)
        parts["liked"] = likes
        seen = set(self.model.collaborative_.seen_movies_.get(visitor.user_id, [])) | set(visitor.favorites) | set(visitor.ratings)
        return parts, likes, seen

    def recommend(self, visitor: Visitor, n: int) -> dict:
        """Build personalized, seed-similarity and genre rows in one request."""
        parts, likes, seen = self.profile(visitor)
        scores, _ = self.model.blend_components(visitor.user_id, parts)
        ids = self.model.movie_ids_

        def pick(values: np.ndarray, count: int, genre: str | None = None, rated_only: bool = False) -> list[int]:
            eligible = ~np.isin(ids, list(seen)) & (values > 0)
            if visitor.cinema != "all":
                eligible &= np.array([self.catalog[int(mid)]["cinema"] == visitor.cinema for mid in ids])
            if genre:
                eligible &= np.array([genre in self.catalog[int(mid)]["genres"] for mid in ids])
            if rated_only:
                eligible &= self.model.item_counts_ > 0
            rows = np.flatnonzero(eligible)
            return rows[np.lexsort((ids[rows], -values[rows]))[:count]].tolist()

        def cards(rows: list[int], values: np.ndarray, fixed_reason: str | None = None) -> list[dict]:
            matches = None
            if rows and likes:
                matches = cosine_similarity(self.model.content_.movie_vectors_[rows], self.model.content_.movie_vectors_[[self.model.movie_index_[mid] for mid in likes]])
            result = []
            for index, position in enumerate(rows):
                reason = fixed_reason or "Picked from the movies you've enjoyed."
                if not fixed_reason and matches is not None and matches[index].max() > 0:
                    source = likes[int(matches[index].argmax())]
                    reason = f"Because you liked {self.catalog[source]['title']}"
                result.append({**self.catalog[int(ids[position])], "predicted_score": float(values[position]), "reason": reason})
            return result

        items = cards(pick(scores, n), scores)
        positive_feedback = [mid for mid, rating in visitor.ratings.items() if rating >= 4]
        seed = positive_feedback[-1] if positive_feedback else (likes[0] if likes else None)
        because = None
        if seed is not None:
            similar = np.clip(cosine_similarity(self.model.content_.movie_vectors_[self.model.movie_index_[seed]], self.model.content_.movie_vectors_).ravel(), 0, 1)
            because = {"title": f"Because you watched {self.catalog[seed]['title']}", "seed_movie_id": seed,
                       "items": cards(pick(similar, min(n, 6)), similar, f"Because you liked {self.catalog[seed]['title']}")}
        preferred = visitor.genres
        if not preferred:
            counts: dict[str, int] = {}
            for mid in likes:
                for genre in self.catalog[mid]["genres"]:
                    counts[genre] = counts.get(genre, 0) + 1
            preferred = sorted(counts, key=lambda genre: (-counts[genre], genre))[:2]
        # New regional films have metadata, not votes: use personalized content
        # in those genre rows instead of describing an unrated film as popular.
        genre_values = scores if visitor.cinema != "all" else (self.popularity - 0.5) / 4.5
        genre_rows = [{"title": f"Top picks in {genre}", "genre": genre,
                       "items": cards(pick(genre_values, min(n, 6), genre, rated_only=visitor.cinema == "all"), genre_values,
                                      f"A {genre.lower()} pick inspired by your favorites." if visitor.cinema != "all" else f"A well-loved {genre.lower()} movie.")}
                      for genre in preferred]
        return {"session_id": visitor.token, "items": items, "because": because, "genre_rows": genre_rows,
                "ratings": visitor.ratings, "favorite_genres": visitor.genres, "cinema": visitor.cinema}
