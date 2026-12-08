"""Run with: python -m movie_recommender.pipeline --skip-tmdb"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

from .config import CACHE_PATH, PROCESSED_DIR, RAW_DIR
from .data import download_movielens, load_movielens
from .preprocess import build_metadata, save_outputs
from .tmdb import TMDBAuthError, TMDBCache, TMDBClient

LOGGER = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download, enrich and clean MovieLens.")
    parser.add_argument("--skip-tmdb", action="store_true", help="Use existing cached metadata without making TMDB requests.")
    parser.add_argument("--limit", type=int, help="Fetch at most N uncached TMDB IDs; still output the complete catalog.")
    parser.add_argument("--force-download", action="store_true", help="Replace local MovieLens files with a fresh download.")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--cache-path", type=Path, default=CACHE_PATH)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    dataset_dir = download_movielens(args.raw_dir, force=args.force_download)
    data = load_movielens(dataset_dir)
    with TMDBCache(args.cache_path) as cache:
        client = TMDBClient(cache, min_interval=float(os.getenv("TMDB_REQUEST_INTERVAL", "0.25")))
        try:
            if not args.skip_tmdb:
                if client.has_credentials:
                    stats = client.enrich(data.links, limit=args.limit, progress=not args.no_progress)
                    LOGGER.info("TMDB run: %s", stats)
                else:
                    LOGGER.warning("No TMDB credential found. Building with cached metadata only. Add TMDB_API_KEY to .env and rerun to enrich.")
            metadata = build_metadata(data, cache.snapshot())
        except TMDBAuthError as error:
            raise SystemExit(str(error)) from None
        finally:
            client.close()
    report = save_outputs(data, metadata, args.output_dir)
    print(json.dumps(report, indent=2))
    print(f"Saved {args.output_dir / 'movies_metadata.csv'}")


if __name__ == "__main__":
    main()

