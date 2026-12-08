"""Chronological splitting and explicit, full-catalog ranking metrics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from .hybrid import HybridRecommender
from .model_utils import validate_ratings


@dataclass
class TemporalSplit:
    """Three disjoint rating tables, with strict within-user time ordering."""

    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame


def temporal_split(
    ratings: pd.DataFrame, validation_fraction: float = 0.2, test_fraction: float = 0.2,
) -> TemporalSplit:
    """Split each user's timestamp groups near 60/20/20; never break a timestamp tie.

    At least three distinct timestamps per user are required. Whole simultaneous
    groups make actual fractions approximate, but ensure train < validation < test.
    """
    validate_ratings(ratings)
    if "timestamp" not in ratings or ratings["timestamp"].isna().any():
        raise ValueError("Non-null timestamp values are required")
    if not (0 < validation_fraction < 1 and 0 < test_fraction < 1 and validation_fraction + test_fraction < 1):
        raise ValueError("Validation/test fractions must be positive and sum to less than 1")
    tables: list[list[pd.DataFrame]] = [[], [], []]
    for uid, group in ratings.groupby("userId", sort=True):
        group = group.sort_values(["timestamp", "movieId"])
        counts = group.groupby("timestamp", sort=True).size()
        if len(counts) < 3:
            raise ValueError(f"User {uid} needs at least three distinct timestamps")
        cumulative = counts.cumsum().to_numpy()
        first = int(np.searchsorted(cumulative, len(group) * (1 - validation_fraction - test_fraction))) + 1
        first = min(max(first, 1), len(counts) - 2)
        second = int(np.searchsorted(cumulative, len(group) * (1 - test_fraction))) + 1
        second = min(max(second, first + 1), len(counts) - 1)
        cut1, cut2 = counts.index[first - 1], counts.index[second - 1]
        tables[0].append(group[group["timestamp"] <= cut1])
        tables[1].append(group[(group["timestamp"] > cut1) & (group["timestamp"] <= cut2)])
        tables[2].append(group[group["timestamp"] > cut2])
    return TemporalSplit(*(pd.concat(parts).reset_index(drop=True) for parts in tables))


def ranking_metrics(recommended: Iterable[int], relevant: set[int], k: int = 10) -> dict[str, float]:
    """Binary Precision/Recall/NDCG@k; precision always divides by k, even on abstention.

    Users without relevant held-out items are excluded from ranking aggregates,
    so this function requires a nonempty relevant set. RMSE still includes them.
    """
    if k < 1 or not relevant:
        raise ValueError("k must be positive and relevant must be nonempty")
    ranked = list(recommended)[:k]
    if len(set(ranked)) != len(ranked):
        raise ValueError("Recommendations must not contain duplicate movie IDs")
    hits = np.array([mid in relevant for mid in ranked], dtype=float)
    dcg = float((hits / np.log2(np.arange(2, len(hits) + 2))).sum())
    ideal = float((1 / np.log2(np.arange(2, min(k, len(relevant)) + 2))).sum())
    return {"precision_at_10": float(hits.sum() / k), "recall_at_10": float(hits.sum() / len(relevant)),
            "ndcg_at_10": dcg / ideal}


def hybrid_label(alpha: float) -> str:
    """Stable names for the alpha grid and its per-pair score columns."""
    return f"Hybrid@{alpha:.2f}"


def score_holdout(
    model: HybridRecommender, holdout: pd.DataFrame, alpha_grid: Iterable[float],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Score all unseen catalog candidates; return aggregate, per-user and per-pair data.

    holdout labels enter only metrics/prediction records, never profile creation,
    candidate selection, normalization, popularity, feature fitting or training.
    No negative sampling and no use of held-out scores to define a candidate set.
    """
    alphas = list(alpha_grid)
    names = ["Popularity", "Content", "SVD"] + [hybrid_label(alpha) for alpha in alphas]
    covered: dict[str, set[int]] = {name: set() for name in names}
    user_rows: list[dict[str, object]] = []
    pair_frames: list[pd.DataFrame] = []
    pop = model.popularity_.ranking_.set_index("movieId").loc[model.movie_ids_, "score"].to_numpy()
    for uid, held in holdout.groupby("userId", sort=True):
        uid = int(uid)
        if held["movieId"].isin(model.collaborative_.get_watched_movies(uid)).any():
            raise ValueError("Held-out interactions overlap the fitted user history")
        parts = model.score_components(uid, require_onboarding=False)
        scores = {"Popularity": pop, "Content": parts["content"], "SVD": parts["svd_ratings"]}
        for alpha in alphas:
            scores[hybrid_label(alpha)] = model.blend_components(uid, parts, alpha)[0]
        pair = held[["userId", "movieId", "rating", "timestamp"]].copy()
        positions = [model.movie_index_[int(mid)] for mid in held["movieId"]]
        for name in names:
            pair[name] = scores[name][positions]
        pair_frames.append(pair)
        relevant = set(held.loc[held["rating"] >= model.like_threshold, "movieId"].astype(int))
        if not relevant:
            continue
        seen = model.collaborative_.get_watched_movies(uid)
        available = ~np.isin(model.movie_ids_, list(seen))
        for name in names:
            # Pure content and hybrid abstain when every available score is zero.
            valid = available & (scores[name] > 0)
            rows = np.flatnonzero(valid)
            order = np.lexsort((model.movie_ids_[rows], -scores[name][rows]))[:10]
            recommended = model.movie_ids_[rows[order]].tolist()
            covered[name].update(recommended)
            user_rows.append({"model": name, "userId": uid, "relevant_items": len(relevant),
                              "returned_items": len(recommended), **ranking_metrics(recommended, relevant)})
    by_user = pd.DataFrame(user_rows)
    if by_user.empty:
        raise ValueError("No held-out ratings meet the relevance threshold")
    pairs = pd.concat(pair_frames, ignore_index=True)
    results = []
    for name in names:
        group = by_user.loc[by_user["model"] == name]
        prediction = None
        if name in ("Popularity", "SVD"):
            prediction = pairs[name].to_numpy()
        elif name == "Content" and "Content" in model.rating_calibrators_:
            prediction = model.rating_calibrators_["Content"].predict(pairs[name].to_numpy())
        elif name == hybrid_label(model.alpha_max) and "Hybrid" in model.rating_calibrators_:
            prediction = model.rating_calibrators_["Hybrid"].predict(pairs[name].to_numpy())
        rmse = float(np.sqrt(np.mean((pairs["rating"].to_numpy() - prediction) ** 2))) if prediction is not None else float("nan")
        results.append({"model": name, "rmse": rmse,
                        **group[["precision_at_10", "recall_at_10", "ndcg_at_10"]].mean().to_dict(),
                        "catalog_coverage": len(covered[name]) / len(model.movie_ids_),
                        "recommended_unique_movies": len(covered[name]), "ranking_users": len(group),
                        "rating_pairs": len(pairs)})
    return pd.DataFrame(results), by_user, pairs


def paired_ndcg_interval(by_user: pd.DataFrame, hybrid_name: str, seed: int = 42) -> list[float]:
    """User-bootstrap 95% interval for Hybrid minus SVD NDCG; descriptive, not a tuning signal."""
    pivot = by_user.pivot(index="userId", columns="model", values="ndcg_at_10")
    differences = (pivot[hybrid_name] - pivot["SVD"]).to_numpy()
    rng = np.random.default_rng(seed)
    means = [rng.choice(differences, size=len(differences), replace=True).mean() for _ in range(1000)]
    return np.quantile(means, [0.025, 0.975]).tolist()
