"""Resumable TMDB enrichment with a durable, per-movie SQLite cache.

A successful result or confirmed 404 is reused indefinitely. Temporary failures
are recorded for visibility but retried on the next run, not cached as missing.
"""

from __future__ import annotations

import json
import logging
import os
import random
import sqlite3
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Callable

import pandas as pd
import requests
from tqdm.auto import tqdm

from .config import CACHE_PATH

LOGGER = logging.getLogger(__name__)
TERMINAL_STATUSES = {"ok", "not_found"}


class TMDBAuthError(RuntimeError):
    """Stop quickly when the same invalid credentials would fail for every movie."""


class TMDBRequestError(RuntimeError):
    """A request failed after bounded retries; it is safe to resume later."""


class TMDBCache:
    def __init__(self, path: Path = CACHE_PATH):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, timeout=30)
        self.connection.execute("""
            CREATE TABLE IF NOT EXISTS movies (
                tmdb_id INTEGER NOT NULL,
                language TEXT NOT NULL,
                status TEXT NOT NULL,
                payload TEXT NOT NULL,
                fetched_at TEXT NOT NULL,
                PRIMARY KEY (tmdb_id, language)
            )
        """)
        self.connection.commit()

    def get(self, tmdb_id: int, language: str = "en-US") -> dict | None:
        row = self.connection.execute(
            "SELECT status, payload, fetched_at FROM movies WHERE tmdb_id=? AND language=?",
            (int(tmdb_id), language),
        ).fetchone()
        if row is None:
            return None
        return {"status": row[0], "data": json.loads(row[1]), "fetched_at": row[2]}

    def put(self, tmdb_id: int, language: str, status: str, data: dict) -> None:
        # Each transaction commits one movie, so Ctrl+C preserves completed work.
        with self.connection:
            self.connection.execute(
                "INSERT OR REPLACE INTO movies VALUES (?, ?, ?, ?, ?)",
                (int(tmdb_id), language, status, json.dumps(data, ensure_ascii=False),
                 datetime.now(timezone.utc).isoformat()),
            )

    def snapshot(self, language: str = "en-US") -> dict[int, dict]:
        rows = self.connection.execute(
            "SELECT tmdb_id, status, payload, fetched_at FROM movies WHERE language=?", (language,)
        )
        return {
            row[0]: {"status": row[1], "data": json.loads(row[2]), "fetched_at": row[3]}
            for row in rows
        }

    def close(self) -> None:
        self.connection.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def retry_after_seconds(value: str | None) -> float:
    """Retry-After can be a number of seconds or an HTTP date."""
    if not value:
        return 0.0
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            moment = parsedate_to_datetime(value)
            if moment.tzinfo is None:
                moment = moment.replace(tzinfo=timezone.utc)
            return max(0.0, (moment - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return 0.0


def normalize_payload(payload: dict) -> dict:
    """Keep useful fields only; sort actors by billing order, not alphabetically."""
    credits = payload.get("credits")
    keywords = payload.get("keywords")
    # A failed appended endpoint must not become a permanent, apparently complete cache hit.
    if not isinstance(credits, dict) or not isinstance(keywords, dict):
        raise ValueError("Missing appended credits or keywords")
    if not isinstance(credits.get("cast"), list) or not isinstance(credits.get("crew"), list):
        raise ValueError("Invalid credits")
    if not isinstance(keywords.get("keywords"), list):
        raise ValueError("Invalid keywords")
    actors = sorted(credits["cast"], key=lambda actor: actor.get("order", 999999))
    cast = list(dict.fromkeys(actor["name"].strip() for actor in actors if actor.get("name")))[:5]
    directors = list(dict.fromkeys(
        person["name"].strip() for person in credits["crew"]
        if person.get("job") == "Director" and person.get("name")
    ))
    return {
        "overview": (payload.get("overview") or "").strip(),
        "cast": cast,
        "director": directors,  # Preserve co-directors rather than choosing one arbitrarily.
        "keywords": list(dict.fromkeys(
            item["name"].strip() for item in keywords["keywords"] if item.get("name")
        )),
        "poster_path": payload.get("poster_path") or "",
        "release_date": payload.get("release_date") or "",
    }


class TMDBClient:
    def __init__(
        self, cache: TMDBCache, api_key: str | None = None,
        access_token: str | None = None, language: str = "en-US",
        min_interval: float = 0.25, max_retries: int = 4,
        session: requests.Session | None = None, sleep: Callable = time.sleep,
    ):
        if min_interval < 0 or max_retries < 0:
            raise ValueError("min_interval and max_retries must be nonnegative")
        self.cache = cache
        self.api_key = api_key or os.getenv("TMDB_API_KEY", "").strip()
        self.access_token = access_token or os.getenv("TMDB_ACCESS_TOKEN", "").strip()
        self.language = language
        self.min_interval = min_interval
        self.max_retries = max_retries
        self.session = session or requests.Session()
        self.sleep = sleep
        self._last_request = 0.0

    @property
    def has_credentials(self) -> bool:
        return bool(self.api_key or self.access_token)

    def fetch_movie(self, tmdb_id: int) -> dict:
        tmdb_id = int(tmdb_id)
        cached = self.cache.get(tmdb_id, self.language)
        if cached and cached["status"] in TERMINAL_STATUSES:
            return cached
        if not self.has_credentials:
            raise TMDBAuthError("Set TMDB_API_KEY or TMDB_ACCESS_TOKEN in .env, or use --skip-tmdb.")

        params = {"language": self.language, "append_to_response": "credits,keywords"}
        headers = {"Accept": "application/json"}
        if self.access_token:
            headers["Authorization"] = f"Bearer {self.access_token}"
        else:
            params["api_key"] = self.api_key

        reason = "request_failed"
        for attempt in range(self.max_retries + 1):
            pause = self.min_interval - (time.monotonic() - self._last_request)
            if pause > 0:
                self.sleep(pause)
            self._last_request = time.monotonic()
            retry_after = 0.0
            response = None
            try:
                response = self.session.get(
                    f"https://api.themoviedb.org/3/movie/{tmdb_id}",
                    params=params, headers=headers, timeout=(10, 30),
                )
                code = response.status_code
                if code in (401, 403):
                    raise TMDBAuthError("TMDB rejected credentials (401/403). Check your .env file.")
                if code == 404:
                    self.cache.put(tmdb_id, self.language, "not_found", {})
                    return self.cache.get(tmdb_id, self.language)
                if code == 200:
                    data = normalize_payload(response.json())
                    self.cache.put(tmdb_id, self.language, "ok", data)
                    return self.cache.get(tmdb_id, self.language)
                reason = f"http_{code}"
                if code != 429 and code != 408 and not 500 <= code < 600:
                    break
                retry_after = retry_after_seconds(response.headers.get("Retry-After"))
            except (requests.RequestException, ValueError, TypeError, KeyError, AttributeError):
                # Request exception strings can contain the API key in the URL: never log them.
                reason = "network_or_invalid_response"
            finally:
                if response is not None:
                    response.close()
            if attempt < self.max_retries:
                delay = max(retry_after, min(2 ** attempt, 30) + random.uniform(0, 0.5))
                LOGGER.warning("Retrying TMDB movie %s (%s) after %.1fs", tmdb_id, reason, delay)
                self.sleep(delay)
            elif reason == "http_429":
                # Rate limits apply to the client, not just this ID. Even when this
                # movie exhausts its retries, wait before the batch requests another.
                self.sleep(max(retry_after, min(2 ** attempt, 30)))

        self.cache.put(tmdb_id, self.language, "error", {"error": reason})
        raise TMDBRequestError(f"TMDB movie {tmdb_id}: {reason}; rerun to retry.")

    def enrich(self, links: pd.DataFrame, limit: int | None = None, progress: bool = True) -> dict:
        """Process unique IDs; a smoke-test limit applies only to uncached IDs."""
        if limit is not None and limit < 1:
            raise ValueError("limit must be positive")
        ids = links["tmdbId"].dropna().astype(int).drop_duplicates()
        stats = {"cached": 0, "ok": 0, "not_found": 0, "error": 0, "deferred": 0}
        attempted = 0
        for tmdb_id in tqdm(ids, desc="TMDB movies", disable=not progress):
            cached = self.cache.get(tmdb_id, self.language)
            if cached and cached["status"] in TERMINAL_STATUSES:
                stats["cached"] += 1
                continue
            if limit is not None and attempted >= limit:
                stats["deferred"] += 1
                continue
            attempted += 1
            try:
                result = self.fetch_movie(tmdb_id)
                stats[result["status"]] += 1
            except TMDBRequestError as error:
                LOGGER.warning("%s", error)
                stats["error"] += 1
        return stats

    def close(self) -> None:
        self.session.close()
