"""Exercise the frontend against the real API, using an in-process HTTP transport."""

import requests
import pytest
from pathlib import Path
from streamlit.testing.v1 import AppTest

from app.client import MovieAPI, MovieAPIError
from app.ui import search_movies, available_genres

APP_PATH = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.fixture
def ui_transport(web_client, monkeypatch):
    def request(self, method, path, body=None, session_id=None, params=None):
        response = web_client.request(method, path, json=body, params=params,
                                      headers={"X-Session-ID": session_id} if session_id else {})
        if response.status_code >= 400:
            raise MovieAPIError(response.json()["detail"]["message"])
        return response.json()
    monkeypatch.setattr(MovieAPI, "request", request)
    search_movies.clear()
    available_genres.clear()


def test_onboarding_search_rating_and_edit_preferences(ui_transport):
    app = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not app.exception
    assert next(button for button in app.button if button.label == "Find my next movie").disabled
    for query in ["Toy Story", "Space Story", "Adventure"]:
        app.text_input[0].input(query).run()
        next(button for button in app.button if button.label == "Add to favorites").click().run()
    app.multiselect[0].select("Drama").run()
    next(button for button in app.button if button.label == "Find my next movie").click().run()
    assert not app.exception
    assert "Recommended for you" in [item.value for item in app.subheader]
    assert "Top picks in Drama" in [item.value for item in app.subheader]
    # Search any film and use the real 0-based feedback widget to submit five stars.
    app.text_input[0].input("The Witness").run()
    feedback = next(widget for widget in app.get("feedback") if widget.key == "stars_search_5")
    feedback.set_value(4).run()
    assert not app.exception
    assert app.session_state["ratings"][5] == 5
    assert 5 not in {movie["movie_id"] for movie in app.session_state["home_data"]["items"]}
    assert 4 in {movie["movie_id"] for movie in app.session_state["home_data"]["items"]}
    next(button for button in app.button if button.label == "Edit my favorites").click().run()
    assert len(app.session_state["favorite_movies"]) == 3
    assert not app.exception


def test_search_empty_state_is_friendly(ui_transport):
    app = AppTest.from_file(APP_PATH).run()
    app.text_input[0].input("not a real movie zzxx").run()
    assert any("No films found" in message.value for message in app.info)
    assert not app.exception


def test_unavailable_library_hides_connection_details(monkeypatch):
    def unavailable(*args, **kwargs):
        raise requests.ConnectionError("private-host stack trace")
    monkeypatch.setattr(requests, "request", unavailable)
    search_movies.clear()
    available_genres.clear()
    app = AppTest.from_file(APP_PATH).run()
    assert not app.exception
    assert any("couldn't reach" in warning.value for warning in app.warning)
    assert "private-host" not in str(app)
