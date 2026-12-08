from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from unittest.mock import Mock

import pandas as pd
import pytest
import requests

from movie_recommender.tmdb import (
    TMDBAuthError, TMDBCache, TMDBClient, TMDBRequestError, retry_after_seconds,
)


def response(code, payload=None, headers=None):
    result = Mock(status_code=code, headers=headers or {})
    result.json.return_value = payload
    return result


def client(cache, responses, **kwargs):
    session = Mock()
    session.get.side_effect = responses
    return TMDBClient(cache, api_key="test-secret", session=session, sleep=Mock(), min_interval=0, **kwargs)


def test_success_is_durable_and_fetches_all_fields_once(tmp_path, tmdb_payload):
    path = tmp_path / "cache.sqlite3"
    with TMDBCache(path) as cache:
        api = client(cache, [response(200, tmdb_payload)])
        first = api.fetch_movie(862)
        assert first == api.fetch_movie(862)
        assert api.session.get.call_count == 1
        assert first["data"]["cast"] == [f"Actor {i}" for i in range(5)]
        assert first["data"]["director"] == ["A Director"]
        assert first["data"]["overview"] == "A story about toys."
        assert api.session.get.call_args.kwargs["params"]["append_to_response"] == "credits,keywords"
    with TMDBCache(path) as cache:
        api = client(cache, [])
        assert api.fetch_movie(862) == first
        api.session.get.assert_not_called()


def test_404_is_cached_but_invalid_credentials_are_not(tmp_path):
    with TMDBCache(tmp_path / "cache.db") as cache:
        api = client(cache, [response(404), response(401)])
        assert api.fetch_movie(1)["status"] == "not_found"
        assert api.fetch_movie(1)["status"] == "not_found"
        with pytest.raises(TMDBAuthError):
            api.fetch_movie(2)
        assert cache.get(2) is None
        assert api.session.get.call_count == 2


def test_rate_limit_respects_retry_after(tmp_path, tmdb_payload):
    with TMDBCache(tmp_path / "cache.db") as cache:
        api = client(cache, [response(429, headers={"Retry-After": "7"}), response(200, tmdb_payload)])
        assert api.fetch_movie(1)["status"] == "ok"
        api.sleep.assert_called_once_with(7.0)


def test_final_429_still_waits_before_batch_moves_on(tmp_path):
    with TMDBCache(tmp_path / "cache.db") as cache:
        api = client(cache, [response(429, headers={"Retry-After": "7"})], max_retries=0)
        with pytest.raises(TMDBRequestError):
            api.fetch_movie(1)
        api.sleep.assert_called_once_with(7.0)
        assert cache.get(1)["status"] == "error"


@pytest.mark.parametrize("failure", [response(503), requests.Timeout("URL contains test-secret")])
def test_temporary_failure_is_retried_next_run(tmp_path, tmdb_payload, failure, caplog):
    with TMDBCache(tmp_path / "cache.db") as cache:
        api = client(cache, [failure, response(200, tmdb_payload)], max_retries=0)
        with pytest.raises(TMDBRequestError):
            api.fetch_movie(1)
        assert cache.get(1)["status"] == "error"
        assert api.fetch_movie(1)["status"] == "ok"
        assert "test-secret" not in caplog.text


def test_incomplete_appended_response_is_not_cached_as_success(tmp_path, tmdb_payload):
    with TMDBCache(tmp_path / "cache.db") as cache:
        api = client(cache, [response(200, {"overview": "partial"}), response(200, tmdb_payload)])
        assert api.fetch_movie(1)["status"] == "ok"
        assert api.session.get.call_count == 2


def test_empty_metadata_is_valid_missing_data(tmp_path, tmdb_payload):
    tmdb_payload.update(overview=None, poster_path=None)
    tmdb_payload["credits"] = {"cast": [], "crew": []}
    tmdb_payload["keywords"] = {"keywords": []}
    with TMDBCache(tmp_path / "cache.db") as cache:
        result = client(cache, [response(200, tmdb_payload)]).fetch_movie(1)
        assert result["status"] == "ok"
        assert result["data"]["overview"] == ""
        assert result["data"]["cast"] == []


def test_limit_counts_only_uncached_unique_ids(tmp_path, tmdb_payload):
    with TMDBCache(tmp_path / "cache.db") as cache:
        cache.put(1, "en-US", "not_found", {})
        api = client(cache, [response(200, tmdb_payload)])
        links = pd.DataFrame({"tmdbId": pd.Series([1, 2, 2, None, 3], dtype="Int64")})
        stats = api.enrich(links, limit=1, progress=False)
        assert stats == {"cached": 1, "ok": 1, "not_found": 0, "error": 0, "deferred": 1}
        assert api.session.get.call_count == 1


def test_cache_separates_languages(tmp_path):
    with TMDBCache(tmp_path / "cache.db") as cache:
        cache.put(1, "en-US", "ok", {"overview": "English"})
        cache.put(1, "fr-FR", "ok", {"overview": "French"})
        assert cache.snapshot()[1]["data"]["overview"] == "English"
        assert cache.get(1, "fr-FR")["data"]["overview"] == "French"


def test_retry_after_supports_http_dates():
    future = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=30), usegmt=True)
    assert 28 <= retry_after_seconds(future) <= 30
    assert retry_after_seconds("invalid") == 0
    assert retry_after_seconds("-1") == 0

