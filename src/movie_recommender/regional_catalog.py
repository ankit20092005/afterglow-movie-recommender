"""Extend the serving catalog with verified Hindi and Bengali films.

Only metadata is added. New films have no invented ratings, and the original
MovieLens CSV/benchmark stays unchanged. Stable seed IDs survive rebuilds.
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import pandas as pd

from .content import build_content_text

CINEMAS = {"all": "All movies", "bollywood": "Bollywood (Hindi)", "bengali": "Bengali"}
SEED_PATH = Path(__file__).with_name("resources") / "indian_movies.json"


def title_key(title: str) -> str:
    """Compare alternate international titles without punctuation or articles."""
    title = re.sub(r", (The|A|An)$", r"", title, flags=re.IGNORECASE)
    title = re.sub(r"^(The|A|An)\s+", "", title, flags=re.IGNORECASE)
    return re.sub(r"[^\w]", "", unicodedata.normalize("NFKC", title).casefold())


def _lists(value: object) -> list[str]:
    return json.loads(value) if isinstance(value, str) and value else []


def extend_catalog(movies: pd.DataFrame, seed_path: Path = SEED_PATH) -> pd.DataFrame:
    """Deduplicate against MovieLens before attaching regional metadata.

    IMDb IDs take precedence. A unique title/alias match within one year allows
    festival-vs-theatrical release differences. Ambiguity is an error, never a
    silent merge. Unclassified movies remain unclassified, not 'Hollywood'.
    """
    result = movies.copy(deep=True)
    for field, default in {"cinema": "", "original_language": "", "aliases": "[]",
                           "source_url": "", "catalog_source": "movielens"}.items():
        if field not in result:
            result[field] = default
    result = result.set_index("movieId", drop=False)
    seeds = json.loads(Path(seed_path).read_text(encoding="utf-8"))
    if len({entry["seed_id"] for entry in seeds}) != len(seeds):
        raise ValueError("Regional seed IDs must be unique")
    for entry in seeds:
        if entry["cinema"] not in {"bollywood", "bengali"}:
            raise ValueError("Unsupported regional catalog category")
        aliases = [entry["title"], *entry.get("aliases", [])]
        keys = {title_key(alias) for alias in aliases}
        imdb = entry.get("imdb_id", "").removeprefix("tt")
        matches = result.index[result.imdbId.astype(str).eq(imdb)].tolist() if imdb else []
        if not matches:
            nearby = result.loc[(pd.to_numeric(result.year, errors="coerce") - entry["year"]).abs().le(1)]
            matches = [int(mid) for mid, row in nearby.iterrows()
                       if keys.intersection(title_key(part.strip()) for part in
                           [row.clean_title, *re.split(r"[()]", row.clean_title), *_lists(row.aliases)])]
        if len(matches) > 1:
            raise ValueError(f"Ambiguous catalog match for {entry['title']}; supply an IMDb identifier")
        if matches:
            mid = matches[0]
            aliases.extend([result.at[mid, "clean_title"], *_lists(result.at[mid, "aliases"])])
        else:
            mid = entry["seed_id"]
            if mid in result.index:
                raise ValueError(f"Regional movie ID collision: {mid}")
            fresh = {field: "" for field in result.columns}
            fresh.update(movieId=mid, year=entry["year"], tmdbId=pd.NA, imdbId=imdb,
                         rating_count=0, rating_mean=float("nan"), genres="[]", cast="[]",
                         director="[]", keywords="[]", tags="[]", aliases="[]",
                         tmdb_status="missing_id", has_tmdb_metadata=False, has_overview=False,
                         catalog_source="regional_seed")
            # Reindex before assignment avoids pandas inferring dtypes from an
            # all-empty temporary row during incremental concatenation.
            result = result.reindex([*result.index, mid])
            result.loc[mid] = fresh
        result.at[mid, "title"] = f"{entry['title']} ({entry['year']})"
        result.at[mid, "clean_title"] = entry["title"]
        result.at[mid, "year"] = entry["year"]
        result.at[mid, "cinema"] = entry["cinema"]
        result.at[mid, "original_language"] = entry["language"]
        result.at[mid, "source_url"] = entry["source_url"]
        result.at[mid, "aliases"] = json.dumps(list(dict.fromkeys(aliases)), ensure_ascii=False)
        for field in ["genres", "director", "cast"]:
            # Keep richer TMDB/MovieLens fields where already available.
            if not _lists(result.at[mid, field]):
                result.at[mid, field] = json.dumps(entry[field], ensure_ascii=False)
        terms = list(dict.fromkeys([*_lists(result.at[mid, "keywords"]), f"cinema {entry['cinema']}"]))
        result.at[mid, "keywords"] = json.dumps(terms, ensure_ascii=False)
    result = result.reset_index(drop=True).sort_values("movieId").reset_index(drop=True)
    result["movieId"] = result["movieId"].astype("int64")
    result["year"] = pd.to_numeric(result["year"], errors="coerce").astype("Int64")
    result["content_text"] = build_content_text(result)
    return result
