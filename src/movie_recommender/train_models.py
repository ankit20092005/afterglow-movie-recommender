"""Train and save all three base models from Part 1's cleaned local CSV files."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from .collaborative import CollaborativeRecommender
from .config import METADATA_PATH, MODELS_DIR, PROCESSED_DIR
from .content import ContentRecommender
from .popularity import PopularityRecommender
from .preprocess import load_metadata


def train_and_save_models(
    metadata_path: Path = METADATA_PATH,
    ratings_path: Path = PROCESSED_DIR / "ratings_clean.csv",
    output_dir: Path = MODELS_DIR,
    backend: str = "auto",
    n_factors: int = 50,
    min_votes: float | None = None,
    random_state: int = 42,
) -> dict[str, object]:
    """Fit all inputs as supplied, save three artifacts and return a training summary.

    This is a full-data demo by default, not a held-out evaluation. For evaluation,
    pass a training-only ratings CSV and content appropriate to the training cutoff.
    """
    metadata_path, ratings_path, output_dir = Path(metadata_path), Path(ratings_path), Path(output_dir)
    for path in (metadata_path, ratings_path):
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run python -m movie_recommender.pipeline --skip-tmdb first.")
    movies = load_metadata(metadata_path)
    ratings = pd.read_csv(ratings_path)
    print(f"Training on {len(movies):,} catalog movies and {len(ratings):,} ratings.")
    content = ContentRecommender().fit(movies)
    collaborative = CollaborativeRecommender(backend, n_factors, random_state).fit(ratings, movies)
    popularity = PopularityRecommender(min_votes=min_votes).fit(ratings, movies)

    artifacts = {"content": content, "collaborative": collaborative, "popularity": popularity}
    for name, model in artifacts.items():
        target = model.save(output_dir / f"{name}.joblib")
        print(f"Saved {target}")
    summary = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_scope": "All rows in the supplied files; no evaluation split performed",
        "movies": len(movies), "ratings": len(ratings), "users": int(ratings["userId"].nunique()),
        "collaborative_backend": collaborative.backend_, "n_factors": n_factors, "random_state": random_state,
        "content_features": content.movie_vectors_.shape[1],
        "movies_without_content": int((content.movie_vectors_.getnnz(axis=1) == 0).sum()),
        "movies_with_overview": int(movies["overview"].fillna("").str.strip().ne("").sum()),
        "popularity_min_votes": popularity.min_votes_, "popularity_global_mean": popularity.global_mean_,
        "metadata_sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
        "ratings_sha256": hashlib.sha256(ratings_path.read_bytes()).hexdigest(),
        "versions": {package: version(package) for package in ("pandas", "numpy", "scipy", "scikit-learn", "joblib")},
    }
    if collaborative.backend_ == "surprise_svd":
        summary["versions"]["scikit-surprise"] = version("scikit-surprise")
    (output_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Collaborative backend: {collaborative.backend_}; popularity m={popularity.min_votes_:g}")
    if not summary["movies_with_overview"]:
        print("No TMDB overviews found. Content recommendations use available fields; retrain after enrichment.")
    return summary


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point: python -m movie_recommender.train_models."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=METADATA_PATH)
    parser.add_argument("--ratings", type=Path, default=PROCESSED_DIR / "ratings_clean.csv")
    parser.add_argument("--output-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--backend", choices=["auto", "surprise", "scipy"], default="auto")
    parser.add_argument("--n-factors", type=int, default=50)
    parser.add_argument("--min-votes", type=float, help="Explicit popularity threshold; defaults to 90th percentile of training movie counts")
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args(argv)
    train_and_save_models(args.metadata, args.ratings, args.output_dir, args.backend, args.n_factors, args.min_votes, args.random_state)


if __name__ == "__main__":
    main()
