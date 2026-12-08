"""FastAPI serving layer. Run: python -m uvicorn api.main:app --port 8000."""

from __future__ import annotations

import html
import logging
import os
import re
import textwrap
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from fastapi import FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from movie_recommender.config import CACHE_PATH, METADATA_PATH, MODELS_DIR, CATALOG_PATH, WEBSITE_MODELS_DIR
from movie_recommender.web_service import MovieService, ServiceError

LOGGER = logging.getLogger(__name__)
PositiveId = Annotated[int, Field(strict=True, ge=1)]
Cinema = Literal["all", "bollywood", "bengali"]


class RecommendRequest(BaseModel):
    """Existing user, new favorites, or an existing anonymous session header."""

    model_config = ConfigDict(extra="forbid")
    user_id: PositiveId | None = None
    liked_movie_ids: list[PositiveId] | None = Field(default=None, min_length=3, max_length=5)
    favorite_genres: list[Annotated[str, Field(min_length=1, max_length=40)]] | None = Field(default=None, max_length=5)
    n: int = Field(default=10, ge=1, le=30, strict=True)
    cinema: Cinema | None = None


class RateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    movie_id: PositiveId
    rating: int = Field(ge=1, le=5, strict=True)


class MovieCard(BaseModel):
    movie_id: int
    title: str
    year: int | None
    genres: list[str]
    poster_url: str
    overview: str
    cast: list[str]
    directors: list[str]
    predicted_score: float | None = None
    reason: str | None = None
    cinema: str = ""
    language: str = ""
    source_url: str = ""


class MovieResults(BaseModel):
    total: int
    items: list[MovieCard]


class MovieRow(BaseModel):
    title: str
    items: list[MovieCard]
    seed_movie_id: int | None = None
    genre: str | None = None


class Recommendations(BaseModel):
    session_id: UUID
    items: list[MovieCard]
    because: MovieRow | None
    genre_rows: list[MovieRow]
    ratings: dict[int, int]
    favorite_genres: list[str]
    cinema: Cinema = "all"


def public_movie(movie: dict, request: Request) -> dict:
    """Expand a trusted TMDB path, otherwise use a local poster illustration."""
    path = movie.get("poster_path", "")
    # Server-to-server Docker DNS and reverse-proxy hosts may be unreachable by a browser.
    public_base = os.getenv("API_PUBLIC_URL", "").rstrip("/")
    fallback = f"{public_base}/posters/{movie['movie_id']}.svg" if public_base else str(request.url_for("poster", movie_id=movie["movie_id"]))
    poster = f"https://image.tmdb.org/t/p/w342{path}" if re.fullmatch(r"/[A-Za-z0-9_.-]+\.(?:jpg|png|webp)", path) else fallback
    return {**movie, "poster_url": poster}


def create_app(
    metadata_path: Path | None = None, model_path: Path | None = None,
    session_path: Path = CACHE_PATH.parent / "web_sessions.sqlite3",
) -> FastAPI:
    """Load model/catalog once per process during lifespan startup."""
    regional_ready = CATALOG_PATH.is_file() and (WEBSITE_MODELS_DIR / "hybrid.joblib").is_file()
    metadata_path = metadata_path or (CATALOG_PATH if regional_ready else METADATA_PATH)
    model_path = model_path or ((WEBSITE_MODELS_DIR if regional_ready else MODELS_DIR) / "hybrid.joblib")

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        application.state.service = None
        try:
            application.state.service = MovieService(metadata_path, model_path, session_path)
            LOGGER.info("Movie catalog and hybrid artifact loaded once for this worker.")
        except Exception:
            LOGGER.exception("Could not load assets. Prepare metadata and models, then restart the API.")
        yield
        application.state.service = None

    application = FastAPI(title="Afterglow Movie API", version="1.0.0", lifespan=lifespan)
    origins = [origin.strip() for origin in os.getenv("API_CORS_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501").split(",") if origin.strip()]
    application.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False,
                               allow_methods=["GET", "POST"], allow_headers=["Content-Type", "X-Session-ID"])

    def service() -> MovieService:
        instance = getattr(application.state, "service", None)
        if instance is None:
            raise ServiceError(503, "library_unavailable", "The movie library is taking a little break. Please try again soon.")
        return instance

    @application.exception_handler(ServiceError)
    async def expected_error(request: Request, error: ServiceError) -> JSONResponse:
        return JSONResponse(status_code=error.status, content={"detail": {"code": error.code, "message": error.message}})

    @application.exception_handler(RequestValidationError)
    async def invalid_input(request: Request, error: RequestValidationError) -> JSONResponse:
        fields = sorted({str(issue["loc"][-1]) for issue in error.errors()})
        return JSONResponse(status_code=422, content={"detail": {"code": "invalid_input", "message": "Please check your selections and try again.", "fields": fields}})

    @application.exception_handler(Exception)
    async def unexpected_error(request: Request, error: Exception) -> JSONResponse:
        LOGGER.error("Movie request failed", exc_info=error)
        return JSONResponse(status_code=500, content={"detail": {"code": "unexpected_error", "message": "We couldn't load those movies just now. Please try again."}})

    @application.get("/health")
    def health() -> JSONResponse:
        ready = getattr(application.state, "service", None) is not None
        return JSONResponse(status_code=200 if ready else 503, content={"status": "ok" if ready else "unavailable", "data_ready": ready})

    @application.get("/genres")
    def genres() -> dict:
        return {"genres": service().genres}

    @application.get("/movies", response_model=MovieResults, include_in_schema=False)
    @application.get("/movies/search", response_model=MovieResults)
    def search(request: Request, q: str = Query("", max_length=120), limit: int = Query(12, ge=1, le=100), offset: int = Query(0, ge=0), cinema: Cinema = "all") -> dict:
        total, matches = service().search(q, limit, offset, cinema)
        return {"total": total, "items": [public_movie(movie, request) for movie in matches]}

    @application.get("/movies/{movie_id}", response_model=MovieCard, include_in_schema=False)
    @application.get("/movie/{movie_id}", response_model=MovieCard)
    def details(request: Request, movie_id: int) -> dict:
        return public_movie(service().require_movie(movie_id), request)

    @application.post("/recommend", response_model=Recommendations)
    def recommend(body: RecommendRequest, request: Request, x_session_id: UUID | None = Header(default=None)) -> dict:
        engine = service()
        visitor = engine.prepare_visitor(str(x_session_id) if x_session_id else None, body.user_id, body.liked_movie_ids, body.favorite_genres, body.cinema)
        result = engine.recommend(visitor, body.n)
        result["items"] = [public_movie(movie, request) for movie in result["items"]]
        for row in ([result["because"]] if result["because"] else []) + result["genre_rows"]:
            row["items"] = [public_movie(movie, request) for movie in row["items"]]
        return result

    @application.post("/rate")
    def rate(body: RateRequest, x_session_id: UUID | None = Header(default=None)) -> dict:
        if x_session_id is None:
            raise ServiceError(422, "session_required", "Choose a few favorites before rating movies.")
        engine = service()
        engine.require_movie(body.movie_id)
        visitor = engine.store.rate(str(x_session_id), body.movie_id, body.rating)
        return {"message": "Rating saved. Your picks are ready to refresh.", "movie_id": body.movie_id,
                "rating": body.rating, "ratings": visitor.ratings}

    @application.get("/posters/{movie_id}.svg", name="poster", include_in_schema=False)
    def poster(movie_id: int) -> Response:
        """Safe SVG covers keep missing external artwork from creating empty cards."""
        movie = service().require_movie(movie_id)
        palettes = [("#253b67", "#72b4c8"), ("#633c54", "#eaa47d"), ("#1e544c", "#9ccfb0"), ("#593e78", "#b7a2e2"), ("#69452f", "#efbb78")]
        dark, accent = palettes[movie_id % len(palettes)]
        lines = textwrap.wrap(movie["title"], width=21)[:5]
        title = "".join(f'<tspan x="34" dy="38">{html.escape(line)}</tspan>' for line in lines)
        genre = html.escape(" / ".join(movie["genres"][:2]).upper())
        svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="420" height="630" viewBox="0 0 420 630">
        <defs><linearGradient id="g" x2=".8" y2="1"><stop stop-color="{dark}"/><stop offset="1" stop-color="#10131d"/></linearGradient></defs>
        <rect width="420" height="630" fill="url(#g)"/>
        <circle cx="325" cy="175" r="170" fill="{accent}" opacity=".14"/>
        <circle cx="325" cy="175" r="125" fill="none" stroke="{accent}" stroke-width="1.5" opacity=".6"/>
        <path d="M-40 370 L460 120 L460 260 L-40 510Z" fill="{accent}" opacity=".12"/>
        <rect x="34" y="36" width="34" height="3" rx="1.5" fill="{accent}"/>
        <text x="34" y="76" fill="{accent}" font-family="Arial,sans-serif" font-size="13" letter-spacing="3">AFTERGLOW</text>
        <text x="34" y="{405 - max(0, len(lines)-2)*38}" fill="#f8f5f0" font-family="Georgia,serif" font-size="34">{title}</text>
        <text x="34" y="565" fill="{accent}" font-family="Arial,sans-serif" font-size="12" letter-spacing="1">{genre}</text>
        <text x="34" y="595" fill="#cfccd4" font-family="Arial,sans-serif" font-size="15">{movie['year'] or ''}</text></svg>'''
        return Response(svg, media_type="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})

    return application


app = create_app()

