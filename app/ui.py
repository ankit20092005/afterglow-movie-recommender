"""Streamlit screens and cards for an anonymous, nontechnical movie-night flow."""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from app.client import MovieAPI, MovieAPIError

CINEMA_LABELS = {"all": "All movies", "bollywood": "Bollywood (Hindi)", "bengali": "Bengali"}


@st.cache_data(ttl=120, show_spinner=False)
def search_movies(base_url: str, query: str, cinema: str = "all") -> dict:
    """Only public search results are cached; personal recommendations never are."""
    return MovieAPI(base_url).request("GET", "/movies/search", params={"q": query, "limit": 5, "cinema": cinema})


@st.cache_data(ttl=600, show_spinner=False)
def available_genres(base_url: str) -> list[str]:
    return MovieAPI(base_url).request("GET", "/genres")["genres"]


def initialize_state() -> None:
    defaults = {"page": "onboarding", "favorite_movies": {}, "session_id": None,
                "home_data": None, "ratings": {}, "rating_error": "", "notice": "", "favorite_genres": [], "scroll_top": False, "cinema": "all"}
    for name, default in defaults.items():
        if name not in st.session_state:
            st.session_state[name] = default


def refresh_home(save_preferences: bool = False) -> None:
    """Fetch fresh recommendation rows after onboarding or a rating change."""
    body: dict = {"n": 5, "cinema": st.session_state.cinema}
    if save_preferences or not st.session_state.session_id:
        body.update(liked_movie_ids=list(st.session_state.favorite_movies),
                    favorite_genres=st.session_state.favorite_genres)
    response = MovieAPI().request("POST", "/recommend", body=body, session_id=st.session_state.session_id)
    st.session_state.session_id = response["session_id"]
    st.session_state.ratings = {int(mid): rating for mid, rating in response["ratings"].items()}
    st.session_state.home_data = response


def submit_rating(movie_id: int, widget_key: str) -> None:
    """Streamlit callbacks run before the rerun: invalidate rows after a successful write."""
    selected = st.session_state.get(widget_key)
    if selected is None:
        return
    rating = int(selected) + 1  # st.feedback uses 0–4; the API uses 1–5 stars.
    if st.session_state.ratings.get(movie_id) == rating:
        return
    try:
        result = MovieAPI().request("POST", "/rate", body={"movie_id": movie_id, "rating": rating}, session_id=st.session_state.session_id)
        st.session_state.ratings = {int(mid): value for mid, value in result["ratings"].items()}
        st.session_state.home_data = None
        st.session_state.notice = "Rating saved. Fresh picks are on their way."
        st.session_state.rating_error = ""
    except MovieAPIError as error:
        previous = st.session_state.ratings.get(movie_id)
        st.session_state[widget_key] = previous - 1 if previous else None
        st.session_state.rating_error = str(error)


def change_cinema() -> None:
    """The same preference filters search and every recommendation row."""
    st.session_state.home_data = None


def cinema_picker() -> None:
    st.radio("Explore cinema", list(CINEMA_LABELS), format_func=CINEMA_LABELS.get,
             key="cinema", horizontal=True, on_change=change_cinema)


def movie_card(movie: dict, row_key: str, select: bool = False) -> None:
    """Use escaped presentation HTML plus native accessible Streamlit controls."""
    mid = movie["movie_id"]
    title = html.escape(movie["title"])
    poster = html.escape(movie["poster_url"], quote=True)
    metadata = " · ".join([str(movie["year"])] if movie.get("year") else [])
    genres = " · ".join(movie.get("genres", [])[:2])
    metadata = " · ".join(part for part in [metadata, movie.get("language", ""), genres] if part)
    with st.container(border=True, width=190, key=f"card_{row_key}_{mid}"):
        st.markdown(f'<div class="poster"><img src="{poster}" alt="{title} poster" loading="lazy"></div>'
                    f'<div class="movie-name" title="{title}">{title}</div>'
                    f'<div class="movie-meta">{html.escape(metadata)}</div>', unsafe_allow_html=True)
        if select:
            selected = mid in st.session_state.favorite_movies
            label = "Remove favorite" if selected else "Add to favorites"
            if st.button(label, key=f"pick_{mid}", type="primary" if selected else "secondary",
                         disabled=not selected and len(st.session_state.favorite_movies) >= 5, width="stretch"):
                if selected:
                    st.session_state.favorite_movies.pop(mid)
                else:
                    st.session_state.favorite_movies[mid] = movie
                st.rerun()
        else:
            reason = movie.get("reason") or "Your next discovery starts here."
            st.markdown(f'<div class="why-label">Why this movie?</div><div class="movie-reason">{html.escape(reason)}</div>'
                        '<div class="rate-label">Seen it? Give it a rating</div>', unsafe_allow_html=True)
            key = f"stars_{row_key}_{mid}"
            existing = st.session_state.ratings.get(mid)
            if key not in st.session_state and existing:
                st.session_state[key] = existing - 1
            st.feedback("stars", key=key, on_change=submit_rating, args=(mid, key))
            if movie.get("overview") or movie.get("directors") or movie.get("cast"):
                with st.expander("About the movie"):
                    if movie.get("overview"):
                        st.write(movie["overview"])
                    if movie.get("directors"):
                        st.write("Director: " + ", ".join(movie["directors"]))
                    if movie.get("cast"):
                        st.write("Starring: " + ", ".join(movie["cast"]))
                    if movie.get("source_url"):
                        st.link_button("Film details", movie["source_url"])


def movie_row(title: str, movies: list[dict], key: str, note: str = "") -> None:
    st.subheader(title)
    if note:
        st.markdown(f'<p class="section-note">{html.escape(note)}</p>', unsafe_allow_html=True)
    if not movies:
        st.info("No picks here just yet. Try a different favorite or explore another genre.")
        return
    with st.container(horizontal=True, gap="small", key=f"row_{key}"):
        for movie in movies:
            movie_card(movie, key)
    st.write("")


def onboarding() -> None:
    st.markdown('<section class="hero"><div class="eyebrow">A GOOD NIGHT STARTS WITH A GREAT FILM</div>'
                '<h1>What should we<br>watch tonight?</h1><p>A little of your taste. A whole world of movies.<br>'
                'Find something that stays with you after the credits.</p></section>', unsafe_allow_html=True)
    st.subheader("Start with a few favorites")
    st.markdown('<p class="section-note">Choose 3 to 5 films you love. We’ll take it from there.</p>', unsafe_allow_html=True)
    cinema_picker()
    st.caption("Discover Bollywood, Bengali cinema, and films from around the world.")
    selected = st.session_state.favorite_movies
    if selected:
        with st.container(horizontal=True):
            for mid, movie in list(selected.items()):
                if st.button(f"×  {movie['title']}", key=f"remove_{mid}", help="Remove from favorites"):
                    selected.pop(mid)
                    st.rerun()
    st.markdown(f'<div class="selection-count">{len(selected)} of 5 favorites selected</div>', unsafe_allow_html=True)
    query = st.text_input("Search for a movie", placeholder="Try Dangal, Pather Panchali, Kahaani, or Inception", max_chars=120)
    try:
        with st.spinner("Finding films for you…"):
            results = search_movies(MovieAPI().base_url, query, st.session_state.cinema)
            genres = available_genres(MovieAPI().base_url)
    except MovieAPIError as error:
        st.warning(str(error))
        if st.button("Try again"):
            st.rerun()
        return
    if not results["items"]:
        st.info("No films found. Try a shorter title or another favorite.")
    else:
        with st.container(horizontal=True, gap="small"):
            for movie in results["items"]:
                movie_card(movie, "onboarding", select=True)
    st.multiselect("A few genres you love (optional)", genres, key="favorite_genres", max_selections=3,
                   placeholder="Adventure, comedy, a little mystery…")
    if st.button("Find my next movie", type="primary", disabled=not 3 <= len(selected) <= 5):
        try:
            with st.spinner("Putting together your movie night…"):
                refresh_home(save_preferences=True)
            st.session_state.page = "home"
            st.session_state.scroll_top = True
            st.rerun()
        except MovieAPIError as error:
            st.warning(str(error))
    st.caption("No account needed. Just your taste in movies.")


def homepage() -> None:
    st.markdown('<section class="hero"><div class="eyebrow">YOUR TASTE. YOUR MOVIE NIGHT.</div>'
                '<h1>Your next great watch.</h1><p>Familiar favorites lead to unexpected discoveries. '
                'Rate what you’ve seen to make these picks more you.</p></section>', unsafe_allow_html=True)
    cinema_picker()
    controls = st.columns([4, 1])
    with controls[0]:
        query = st.text_input("Find a film to rate", placeholder="Seen something lately? Search for it here.", max_chars=120)
    with controls[1]:
        st.write("")
        if st.button("Edit my favorites", width="stretch"):
            st.session_state.page = "onboarding"
            st.session_state.scroll_top = True
            st.rerun()
    if st.session_state.notice:
        st.toast(st.session_state.notice, icon="⭐")
        st.session_state.notice = ""
    if st.session_state.rating_error:
        st.warning(st.session_state.rating_error)
    try:
        if st.session_state.home_data is None:
            with st.spinner("Finding your next favorite…"):
                refresh_home()
        if query:
            found = search_movies(MovieAPI().base_url, query, st.session_state.cinema)
            movie_row("Films you searched for", found["items"], "search")
        home = st.session_state.home_data
        movie_row("Recommended for you", home["items"], "recommended", "A fresh lineup, inspired by the films you love.")
        if home.get("because"):
            movie_row(home["because"]["title"], home["because"]["items"], "because")
        for index, row in enumerate(home["genre_rows"]):
            movie_row(row["title"], row["items"], f"genre_{index}")
    except MovieAPIError as error:
        st.warning(str(error))
        if st.button("Refresh my picks"):
            st.session_state.home_data = None
            st.rerun()


def run() -> None:
    """Render the current browser's screen; no technical controls appear in the app."""
    st.set_page_config(page_title="Afterglow · Find your next favorite", page_icon="🎞️", layout="wide", initial_sidebar_state="collapsed")
    st.markdown(f"<style>{Path(__file__).with_name('styles.css').read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)
    initialize_state()
    left, right = st.columns([2, 3])
    left.markdown('<div class="brand"><span>✦</span> AFTERGLOW</div>', unsafe_allow_html=True)
    right.markdown('<div class="brand-note">Less scrolling. More movie nights.</div>', unsafe_allow_html=True)
    if st.session_state.page == "home":
        homepage()
    else:
        onboarding()
    if st.session_state.scroll_top:
        # A screen change should not inherit the previous screen's scroll position.
        components.html("""<script>setTimeout(() => {
            try { window.parent.document.querySelector('[data-testid="stMain"]').scrollTo(0, 0); } catch(e) {}
        }, 100);</script>""", height=0)
        st.session_state.scroll_top = False
    st.markdown('<div class="credits">Movie discoveries powered by your taste.<br>MovieLens data from GroupLens Research. '
                'Indian film facts sourced from Wikipedia. '
                'This product uses the TMDB API but is not endorsed or certified by TMDB.</div>', unsafe_allow_html=True)
