"""Build a ranking-only serving artifact; never overwrite the benchmark reports.

Docker runs this at build time, so neither process trains during startup. The
test split remains untouched. Full rating calibration/evaluation still belongs
to `python -m movie_recommender.evaluate`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from movie_recommender.config import METADATA_PATH, WEBSITE_MODELS_DIR, PROCESSED_DIR, PROJECT_ROOT, CATALOG_PATH
from movie_recommender.evaluation import temporal_split
from movie_recommender.hybrid import HybridRecommender
from movie_recommender.content import ContentRecommender
from movie_recommender.preprocess import load_metadata
from movie_recommender.regional_catalog import extend_catalog


def prepare_demo(metadata_path: Path, ratings_path: Path, output_dir: Path,
                 config_path: Path, backend: str = "auto") -> dict:
    """Fit train+validation using an already selected alpha and record provenance."""
    config = json.loads(config_path.read_text(encoding="utf-8"))
    movies = load_metadata(metadata_path)
    ratings = pd.read_csv(ratings_path)
    split = temporal_split(ratings)
    development = pd.concat([split.train, split.validation], ignore_index=True)
    model = HybridRecommender(alpha_max=config["alpha_max"], history_scale=config["history_scale"],
                              like_threshold=config["like_threshold"], backend=backend,
                              n_factors=50, random_state=42).fit(development, movies)
    # Serving knows the current catalog, including unrated regional films. Learn
    # their cast/director vocabulary from metadata alone; never add test ratings.
    # The offline evaluator retains its stricter training-item vocabulary policy.
    model.content_ = ContentRecommender().fit(movies)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save(output_dir / "hybrid.joblib")
    manifest = {
        "backend": model.collaborative_.backend_, "reference_backend": config["backend"],
        "alpha_max": config["alpha_max"], "train_rows": len(development), "excluded_test_rows": len(split.test),
        "catalog_movies": len(movies), "scope": "Ranking demo; no rating calibration or new test evaluation",
        "content_scope": "Full known serving catalog metadata; no held-out rating labels",
        "metadata_sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
        "ratings_sha256": hashlib.sha256(ratings_path.read_bytes()).hexdigest(),
        "versions": {name: version(name) for name in ["numpy", "pandas", "scipy", "scikit-learn", "joblib"]},
    }
    (output_dir / "demo_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    if manifest["backend"] != manifest["reference_backend"]:
        print("Fallback backend active: the published Surprise benchmark does not describe this artifact.", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["auto", "surprise", "scipy"], default="auto")
    parser.add_argument("--output-dir", type=Path, default=WEBSITE_MODELS_DIR)
    args = parser.parse_args()
    catalog = extend_catalog(load_metadata(METADATA_PATH))
    catalog.to_csv(CATALOG_PATH, index=False, encoding="utf-8")
    print("Serving catalog by cinema:", catalog.cinema.replace("", "other / unclassified").value_counts().to_dict(), flush=True)
    prepare_demo(CATALOG_PATH, PROCESSED_DIR / "ratings_clean.csv", args.output_dir,
                 PROJECT_ROOT / "reports/evaluation/selected_config.json", args.backend)


if __name__ == "__main__":
    main()
