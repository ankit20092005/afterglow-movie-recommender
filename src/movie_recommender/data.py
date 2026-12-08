"""Download MovieLens once and load its four source tables with explicit dtypes."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from .config import RAW_DIR

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
CSV_FILES = ("ratings.csv", "movies.csv", "links.csv", "tags.csv")


@dataclass
class MovieLensData:
    ratings: pd.DataFrame
    movies: pd.DataFrame
    links: pd.DataFrame
    tags: pd.DataFrame


def download_movielens(raw_dir: Path = RAW_DIR, force: bool = False) -> Path:
    """Reuse complete local data; stage downloads so failures do not replace good data."""
    raw_dir = Path(raw_dir)
    dataset_dir = raw_dir / "ml-latest-small"
    if not force and all((dataset_dir / name).is_file() for name in CSV_FILES):
        return dataset_dir
    raw_dir.mkdir(parents=True, exist_ok=True)

    retry = Retry(
        total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"], respect_retry_after_header=True,
    )
    with requests.Session() as session, tempfile.TemporaryDirectory(dir=raw_dir) as tmp:
        session.mount("https://", HTTPAdapter(max_retries=retry))
        archive = Path(tmp) / "movielens.zip"
        with session.get(MOVIELENS_URL, stream=True, timeout=(10, 60)) as response:
            response.raise_for_status()
            with archive.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 128):
                    handle.write(chunk)

        # Copy only named members: arbitrary zip paths can never escape our directory.
        with ZipFile(archive) as zipped:
            required = [f"ml-latest-small/{name}" for name in (*CSV_FILES, "README.txt")]
            if not set(required).issubset(zipped.namelist()):
                raise BadZipFile("MovieLens archive is missing expected files.")
            for member in required:
                target = Path(tmp) / Path(member).name
                with zipped.open(member) as source, target.open("wb") as destination:
                    shutil.copyfileobj(source, destination)

        # Validate all tables before replacing any existing source file.
        load_movielens(Path(tmp))
        dataset_dir.mkdir(parents=True, exist_ok=True)
        for name in (*CSV_FILES, "README.txt"):
            (Path(tmp) / name).replace(dataset_dir / name)
        manifest = {
            "source_url": MOVIELENS_URL,
            "downloaded_at": datetime.now(timezone.utc).isoformat(),
            "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        }
        (dataset_dir / "download_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
    return dataset_dir


def load_movielens(dataset_dir: Path) -> MovieLensData:
    """Preserve missing TMDB IDs and IMDb leading zeros; do not fabricate identifiers."""
    dataset_dir = Path(dataset_dir)
    schemas = {
        "ratings": {"userId": "int64", "movieId": "int64", "rating": "float64", "timestamp": "int64"},
        "movies": {"movieId": "int64", "title": "string", "genres": "string"},
        "links": {"movieId": "int64", "imdbId": "string", "tmdbId": "Int64"},
        "tags": {"userId": "int64", "movieId": "int64", "tag": "string", "timestamp": "int64"},
    }
    tables = {}
    for name, dtypes in schemas.items():
        path = dataset_dir / f"{name}.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run: python -m movie_recommender.pipeline --skip-tmdb")
        frame = pd.read_csv(path, dtype=dtypes)
        missing = set(dtypes) - set(frame.columns)
        if missing:
            raise ValueError(f"{name}.csv is missing columns: {sorted(missing)}")
        tables[name] = frame

    movies, links, ratings = tables["movies"], tables["links"], tables["ratings"]
    if movies.empty or ratings.empty:
        raise ValueError("Movies and ratings must not be empty.")
    for name in ("movies", "links"):
        if tables[name]["movieId"].duplicated().any():
            raise ValueError(f"Duplicate movieId in {name}.csv would multiply rows during joins.")
    if not ratings["rating"].isin([0.5 * i for i in range(1, 11)]).all():
        raise ValueError("MovieLens ratings must be half-star increments from 0.5 to 5.0.")
    for name in ("ratings", "links", "tags"):
        if not tables[name]["movieId"].isin(movies["movieId"]).all():
            raise ValueError(f"{name}.csv contains movie IDs absent from movies.csv.")
    return MovieLensData(**tables)
