"""Shared paths keep scripts, notebooks, API and app on the same dataset."""

from pathlib import Path

from dotenv import load_dotenv

# The editable installation points here regardless of the current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
DATASET_DIR = RAW_DIR / "ml-latest-small"
CACHE_PATH = DATA_DIR / "interim" / "tmdb_cache.sqlite3"
PROCESSED_DIR = DATA_DIR / "processed"
METADATA_PATH = PROCESSED_DIR / "movies_metadata.csv"
MODELS_DIR = PROJECT_ROOT / "models"
CATALOG_PATH = PROCESSED_DIR / "movies_catalog.csv"
WEBSITE_MODELS_DIR = MODELS_DIR / "website"

# Existing environment variables take precedence over the local development file.
load_dotenv(PROJECT_ROOT / ".env", override=False)

