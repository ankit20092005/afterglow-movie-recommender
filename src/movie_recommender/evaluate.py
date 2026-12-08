"""Run the untouched-test benchmark: python -m movie_recommender.evaluate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from .config import METADATA_PATH, MODELS_DIR, PROCESSED_DIR, PROJECT_ROOT
from .evaluation import hybrid_label, paired_ndcg_interval, score_holdout, temporal_split
from .hybrid import HybridRecommender
from .preprocess import load_metadata


def comparison_markdown(results: pd.DataFrame) -> str:
    """Create a portable comparison table without an optional table-formatting package."""
    lines = ["| Model | RMSE ↓ | Precision@10 ↑ | Recall@10 ↑ | NDCG@10 ↑ | Coverage ↑ |",
             "|---|---:|---:|---:|---:|---:|"]
    for row in results.itertuples():
        lines.append(f"| {row.model} | {row.rmse:.4f} | {row.precision_at_10:.4f} | {row.recall_at_10:.4f} | {row.ndcg_at_10:.4f} | {row.catalog_coverage:.2%} |")
    return "\n".join(lines)


def plot_alpha(tuning: pd.DataFrame, validation: pd.DataFrame, path: Path) -> None:
    """Plot validation metrics only; the test set never selects a blend weight."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, metric, label in zip(axes, ["ndcg_at_10", "recall_at_10"], ["NDCG@10", "Recall@10"]):
        ax.plot(tuning["alpha_max"], tuning[metric], marker="o", color="#2467a4", label="Adaptive hybrid")
        for name, color in [("SVD", "#cb6537"), ("Popularity", "#38866a")]:
            baseline = validation.set_index("model").loc[name, metric]
            ax.axhline(baseline, color=color, linestyle="--", label=name)
        best = tuning.loc[tuning["ndcg_at_10"].idxmax()]
        ax.axvline(best["alpha_max"], color="#777777", linestyle=":", label="Selected ceiling")
        ax.set(xlabel="Alpha ceiling (alpha_max)", ylabel=label, xlim=(-0.03, 1.03))
        ax.grid(alpha=0.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Validation tuning · user alpha = alpha_max × ratings / (ratings + 50)")
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def run_evaluation(
    metadata_path: Path = METADATA_PATH,
    ratings_path: Path = PROCESSED_DIR / "ratings_clean.csv",
    output_dir: Path = PROJECT_ROOT / "reports" / "evaluation",
    model_path: Path = MODELS_DIR / "hybrid.joblib", backend: str = "auto",
) -> pd.DataFrame:
    """Tune on validation, freeze choices, refit on train+validation, then score test once.

    The catalog is assumed known in this offline benchmark. TF-IDF is fitted
    only on training movie IDs; tags and precomputed full-data statistics are
    never used. This is per-user chronology, not a global historical replay.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    movies = load_metadata(metadata_path)
    ratings = pd.read_csv(ratings_path)
    split = temporal_split(ratings)
    split_dir = output_dir / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "validation", "test"):
        getattr(split, name).to_csv(split_dir / f"{name}.csv", index=False)
    print(f"Strict per-user split: train={len(split.train):,}, validation={len(split.validation):,}, test={len(split.test):,}", flush=True)

    grid = np.round(np.linspace(0, 1, 11), 2).tolist()
    initial = HybridRecommender(backend=backend).fit(split.train, movies)
    print("Scoring validation against all unseen catalog movies...", flush=True)
    validation, _, validation_pairs = score_holdout(initial, split.validation, grid)
    tuning = validation.loc[validation["model"].str.startswith("Hybrid@")].copy()
    tuning["alpha_max"] = grid
    tuning["mean_effective_user_alpha"] = [np.mean([initial.user_alpha(int(uid), alpha) for uid in split.validation["userId"].unique()]) for alpha in grid]
    # Ties select the smaller ceiling; only validation NDCG drives this decision.
    tuning = tuning.sort_values("alpha_max").reset_index(drop=True)
    best = float(tuning.loc[tuning["ndcg_at_10"].idxmax(), "alpha_max"])
    tuning.drop(columns="rmse").to_csv(output_dir / "alpha_tuning.csv", index=False)
    plot_alpha(tuning, validation, output_dir / "alpha_tuning.png")
    selection = {"alpha_max": best, "history_scale": 50, "selection_metric": "validation NDCG@10",
                 "alpha_grid": grid, "like_threshold": 4.0, "backend": initial.collaborative_.backend_}
    # Write the choice before any test evaluation: a simple audit trail of tuning.
    (output_dir / "selected_config.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")

    calibrators = {}
    for name, score_column in [("Content", "Content"), ("Hybrid", hybrid_label(best))]:
        calibrators[name] = IsotonicRegression(y_min=0.5, y_max=5.0, increasing=True, out_of_bounds="clip").fit(
            validation_pairs[score_column].to_numpy(), validation_pairs["rating"].to_numpy(),
        )
    print(f"Selected alpha_max={best:.2f}; refitting on train+validation with calibration frozen.", flush=True)
    development = pd.concat([split.train, split.validation], ignore_index=True)
    final = HybridRecommender(alpha_max=best, backend=backend).fit(development, movies)
    final.rating_calibrators_ = calibrators
    print("Scoring final test set...", flush=True)
    results, by_user, test_pairs = score_holdout(final, split.test, [best])
    interval = paired_ndcg_interval(by_user, hybrid_label(best))
    results["model"] = results["model"].replace({hybrid_label(best): "Hybrid"})
    results.to_csv(output_dir / "comparison.csv", index=False)
    by_user.to_csv(output_dir / "test_metrics_per_user.csv", index=False)
    # Pair-level files stay under ignored processed data; the report contains aggregate results.
    test_pairs.to_csv(split_dir / "test_predictions.csv", index=False)
    validation_pairs.to_csv(split_dir / "validation_predictions.csv", index=False)
    final.save(model_path)

    test_cold_items = ~split.test["movieId"].isin(development["movieId"])
    protocol = {
        **selection, "seed": 42, "svd_factors": 50, "k": 10,
        "train_rows": len(split.train), "validation_rows": len(split.validation), "test_rows": len(split.test),
        "users": int(ratings["userId"].nunique()), "ranking_users": int(results.iloc[0]["ranking_users"]),
        "users_excluded_without_test_positives": int(ratings["userId"].nunique() - results.iloc[0]["ranking_users"]),
        "catalog_movies": len(movies), "test_ratings_on_new_movies": int(test_cold_items.sum()),
        "test_distinct_new_movies": int(split.test.loc[test_cold_items, "movieId"].nunique()),
        "content_features": final.content_.movie_vectors_.shape[1],
        "movies_with_overview": int(movies["overview"].fillna("").str.strip().ne("").sum()),
        "effective_alpha_mean": float(np.mean([final.user_alpha(int(uid)) for uid in development["userId"].unique()])),
        "hybrid_minus_svd_ndcg_bootstrap_95ci": interval,
        "normalization": "SVD: clip((rating-0.5)/4.5,0,1); content: cosine in [0,1]; no fitted min/max",
        "rating_rmse": "Popularity/SVD native; Content/Hybrid isotonic-calibrated using validation predictions only, frozen before final refit",
        "ranking_protocol": "Binary relevance rating>=4; macro over users with >=1 relevant test item; full catalog minus train+validation history; precision denominator 10",
        "coverage_denominator": "Full catalog; union of top-10 lists for the same eligible ranking users",
        "popularity_ranking": "Weighted rating over the full common candidate catalog; no minimum-vote eligibility filter",
        "catalog_assumption": "Fixed, known catalog; per-user chronology, not a globally time-consistent replay. No release-availability filtering.",
        "leakage_controls": ["Timestamp ties stay together", "Disjoint per-user train/validation/test",
                             "Training-only popularity/history/item counts", "Training-item-only TF-IDF fit; full catalog transform",
                             "Tags, title and exported rating statistics excluded", "Alpha and rating calibration see validation only",
                             "Final refit uses train+validation; test interactions never enter fitted objects"],
        "metadata_sha256": hashlib.sha256(Path(metadata_path).read_bytes()).hexdigest(),
        "ratings_sha256": hashlib.sha256(Path(ratings_path).read_bytes()).hexdigest(),
    }
    (output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    indexed = results.set_index("model")
    winner = indexed["ndcg_at_10"].idxmax()
    rmse_winner = indexed["rmse"].idxmin()
    difference = indexed.loc["Hybrid", "ndcg_at_10"] - indexed.loc["SVD", "ndcg_at_10"]
    summary = [
        f"1. Validation selected alpha_max={best:.2f}; the final mean user weight is {protocol['effective_alpha_mean']:.3f}, with content-only cold starts.",
        f"2. {winner} has the highest test NDCG@10 ({indexed.loc[winner, 'ndcg_at_10']:.4f}); Hybrid minus SVD is {difference:+.4f} (user-bootstrap 95% CI {interval[0]:+.4f} to {interval[1]:+.4f}).",
        f"3. {rmse_winner} has the lowest RMSE ({indexed.loc[rmse_winner, 'rmse']:.4f}); Content/Hybrid use validation-only score-to-rating calibration.",
        f"4. Hybrid recommends {int(indexed.loc['Hybrid', 'recommended_unique_movies'])} unique movies ({indexed.loc['Hybrid', 'catalog_coverage']:.2%} catalog coverage), versus {indexed.loc['SVD', 'catalog_coverage']:.2%} for SVD.",
        f"5. This snapshot has {protocol['content_features']} content features and {protocol['movies_with_overview']} overviews; results are an offline per-user holdout, not a cold-user or global-time benchmark.",
    ]
    report = "\n".join([
        "# MovieLens hybrid evaluation", "", comparison_markdown(results), "",
        f"Evaluated {len(split.test):,} ratings for RMSE and {protocol['ranking_users']} users with at least one >=4-star test movie for ranking; {protocol['users_excluded_without_test_positives']} users have no positive test items.",
        "", "Content and Hybrid RMSE use a validation-fitted isotonic rating estimator. Their ranking metrics use the original cosine/blended scores. Popularity and SVD use native rating estimates.",
        "", "![Validation metrics versus alpha ceiling](alpha_tuning.png)", "", "## Five-line summary", "", *summary,
        "", "## Reproduction and protocol", "", "Run `python -m movie_recommender.evaluate` from the project root.",
        "", "Strict per-user timestamp-group split near 60/20/20. Tune on validation NDCG@10, freeze calibrators, refit all base models on train+validation, and evaluate test once. See protocol.json and selected_config.json for the full audit.",
        "", "The known catalog is fixed; TF-IDF vocabulary/IDF use training movie IDs only. No user tags or full-data popularity statistics are features. This protocol does not prevent cross-user calendar-time overlap and does not model movie release availability; it is not a historical deployment replay.",
        "", "Cold-user onboarding and new-movie overrides are unit tested. All MovieLens users have training history, so these aggregate metrics do not establish cold-user quality. Current TMDB metadata, if later added, is not a historical snapshot.",
        "", "Metric definitions: [Recommenders evaluation documentation](https://recommenders-team.github.io/recommenders/evaluation.html). Rating calibration: [scikit-learn IsotonicRegression](https://scikit-learn.org/stable/modules/generated/sklearn.isotonic.IsotonicRegression.html).", "",
    ])
    (output_dir / "REPORT.md").write_text(report, encoding="utf-8")
    # Windows terminals may use cp1252; keep arrows in the UTF-8 report only.
    print(comparison_markdown(results).replace("↓", "(lower)").replace("↑", "(higher)"), flush=True)
    print("\n".join(summary), flush=True)
    return results


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for a reproducible, no-network evaluation run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=METADATA_PATH)
    parser.add_argument("--ratings", type=Path, default=PROCESSED_DIR / "ratings_clean.csv")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "reports" / "evaluation")
    parser.add_argument("--model-path", type=Path, default=MODELS_DIR / "hybrid.joblib")
    parser.add_argument("--backend", choices=["auto", "surprise", "scipy"], default="auto")
    args = parser.parse_args(argv)
    run_evaluation(args.metadata, args.ratings, args.output_dir, args.model_path, args.backend)


if __name__ == "__main__":
    main()
