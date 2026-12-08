"""Small HTTP client; the frontend never imports or trains ML models."""

from __future__ import annotations

import os

import requests

from movie_recommender.config import PROJECT_ROOT  # Loads the project's .env.


class MovieAPIError(RuntimeError):
    """Only friendly backend messages are exposed to the UI."""


class MovieAPI:
    def __init__(self, base_url: str | None = None) -> None:
        self.base_url = (base_url or os.getenv("MOVIE_API_URL", "http://127.0.0.1:8000")).rstrip("/")

    def request(self, method: str, path: str, body: dict | None = None, session_id: str | None = None, params: dict | None = None) -> dict:
        """Use bounded network waits and hide connection traces from visitors."""
        headers = {"X-Session-ID": session_id} if session_id else {}
        try:
            response = requests.request(method, f"{self.base_url}{path}", json=body, params=params, headers=headers, timeout=(3, 30))
        except requests.RequestException:
            raise MovieAPIError("We couldn't reach the movie library. Please try again in a moment.") from None
        try:
            payload = response.json()
        except ValueError:
            raise MovieAPIError("The movie library is taking a little break. Please try again soon.") from None
        if response.status_code >= 400:
            detail = payload.get("detail", {})
            message = detail.get("message") if isinstance(detail, dict) else None
            raise MovieAPIError(message or "We couldn't complete that just now. Please try again.")
        return payload
