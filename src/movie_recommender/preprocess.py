"""Create one catalog row per MovieLens movie without losing unrated titles."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

from .data import MovieLensData

LIST_COLUMNS = ("genres", "cast", "director", "keywords", "tags")


def clean_text(value: object) -> str:
    if value is None or pd.isna(value):
        return ""
    # Normalize Unicode and whitespace, but preserve readable accents and names.
    return " ".join(unicodedata.normalize("NFKC", str(value)).split())


def clean_ratings(ratings: pd.DataFrame) -> pd.DataFrame:
    """One rating per user/movie pair; latest feedback wins if duplicates appear."""
    result = ratings.sort_values("timestamp", kind="stable").drop_duplicates(
        ["userId", "movieId"], keep="last"
    ).copy()
    result["rated_at"] = pd.to_datetime(result["timestamp"], unit="s", utc=True)
    return result.sort_values(["userId", "movieId"]).reset_index(drop=True)


def _entity_token(value: str) -> str:
    # Keep multi-word names together: "Tom Hanks" becomes "tom_hanks" for TF-IDF.
    return re.sub(r"[^\w]+", "_", clean_text(value).lower()).strip("_")


def build_metadata(data: MovieLensData, cached: dict[int, dict]) -> pd.DataFrame:
    movies = data.movies.copy()
    movies["title"] = movies["title"].map(clean_text)
    movies["year"] = movies["title"].str.extract(r"\((\d{4})\)\s*$", expand=False).astype("Int64")
    movies["clean_title"] = movies["title"].str.replace(r"\s*\(\d{4}\)\s*$", "", regex=True).str.strip()
    movies["genres"] = movies["genres"].fillna("").map(
        lambda value: [genre for genre in value.split("|") if genre and genre != "(no genres listed)"]
    )
    # A left join preserves catalog items that have no TMDB mapping or ratings.
    movies = movies.merge(data.links, on="movieId", how="left", validate="one_to_one")

    enrichment = []
    for tmdb_id in movies["tmdbId"]:
        record = cached.get(int(tmdb_id)) if pd.notna(tmdb_id) else None
        payload = record["data"] if record and record["status"] == "ok" else {}
        status = record["status"] if record else ("missing_id" if pd.isna(tmdb_id) else "not_requested")
        enrichment.append({
            "overview": clean_text(payload.get("overview", "")),
            "cast": payload.get("cast", []),
            "director": payload.get("director", []),
            "keywords": payload.get("keywords", []),
            "poster_path": payload.get("poster_path", ""),
            "release_date": payload.get("release_date", ""),
            "tmdb_status": status,
            "tmdb_fetched_at": record["fetched_at"] if record else "",
        })
    movies = pd.concat([movies.reset_index(drop=True), pd.DataFrame(enrichment)], axis=1)
    fallback_year = pd.to_datetime(movies["release_date"], errors="coerce").dt.year.astype("Int64")
    movies["year"] = movies["year"].fillna(fallback_year)

    tags = data.tags.dropna(subset=["tag"]).copy()
    tags["tag"] = tags["tag"].map(lambda value: clean_text(value).lower())
    grouped_tags = tags.loc[tags["tag"].ne("")].groupby("movieId")["tag"].agg(lambda group: sorted(set(group)))
    movies["tags"] = movies["movieId"].map(grouped_tags).map(lambda value: value if isinstance(value, list) else [])

    ratings = clean_ratings(data.ratings)
    stats = ratings.groupby("movieId")["rating"].agg(rating_count="size", rating_mean="mean")
    movies = movies.merge(stats, on="movieId", how="left", validate="one_to_one")
    movies["rating_count"] = movies["rating_count"].fillna(0).astype("int64")
    # An unrated movie has an unknown average, not an invented zero-star rating.
    movies["has_tmdb_metadata"] = movies["tmdb_status"].eq("ok")
    movies["has_overview"] = movies["overview"].ne("")

    def content_text(row):
        words = [row["clean_title"].lower(), row["overview"].lower()]
        for column in LIST_COLUMNS:
            words.extend(_entity_token(item) for item in row[column])
        return " ".join(word for word in words if word)

    movies["content_text"] = movies.apply(content_text, axis=1)
    # JSON arrays round-trip safely even when names/tags contain commas or quotes.
    for column in LIST_COLUMNS:
        movies[column] = movies[column].map(lambda value: json.dumps(value, ensure_ascii=False))
    return movies.sort_values("movieId").reset_index(drop=True)


def load_metadata(path: Path) -> pd.DataFrame:
    """Read the modeling CSV while preserving identifiers and empty text fields.

    List columns remain JSON strings; use json.loads(row['cast']) when needed.
    """
    return pd.read_csv(
        path, keep_default_na=False,
        na_values={"tmdbId": [""], "year": [""], "rating_mean": [""]},
        dtype={"movieId": "int64", "tmdbId": "Int64", "imdbId": "string", "year": "Int64"},
    )


def save_outputs(data: MovieLensData, metadata: pd.DataFrame, output_dir: Path) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ratings = clean_ratings(data.ratings)
    for name, frame in (("movies_metadata.csv", metadata), ("ratings_clean.csv", ratings)):
        target = output_dir / name
        temporary = target.with_suffix(".csv.tmp")
        frame.to_csv(temporary, index=False, encoding="utf-8")
        temporary.replace(target)

    n_users = ratings["userId"].nunique()
    n_movies = len(metadata)
    observed = len(ratings)
    report = {
        "movies": n_movies,
        "users": int(n_users),
        "ratings": observed,
        "raw_ratings": len(data.ratings),
        "raw_tag_applications": len(data.tags),
        "duplicate_ratings_removed": len(data.ratings) - observed,
        "unrated_catalog_movies": int(metadata["rating_count"].eq(0).sum()),
        "catalog_sparsity": 1 - observed / (n_users * n_movies),
        "tmdb_status_counts": {str(key): int(value) for key, value in metadata["tmdb_status"].value_counts().items()},
        "missing_overviews": int((~metadata["has_overview"]).sum()),
        "missing_years": int(metadata["year"].isna().sum()),
        "missing_genres": int(metadata["genres"].eq("[]").sum()),
    }
    (output_dir / "data_quality.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report

