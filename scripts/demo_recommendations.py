"""Load saved models and print a small recommendation smoke test; no network needed."""

from __future__ import annotations

import argparse
from pathlib import Path

from movie_recommender.collaborative import CollaborativeRecommender
from movie_recommender.config import MODELS_DIR
from movie_recommender.content import ContentRecommender
from movie_recommender.popularity import PopularityRecommender


def main(argv: list[str] | None = None) -> None:
    """Show one seed movie, an averaged profile, one user and the popularity baseline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    parser.add_argument("--user-id", type=int, default=1)
    parser.add_argument("--movie-id", type=int, default=1)
    parser.add_argument("--liked-movie-ids", type=int, nargs="+")
    parser.add_argument("--n", type=int, default=5)
    args = parser.parse_args(argv)
    for name in ("content", "collaborative", "popularity"):
        if not (args.models_dir / f"{name}.joblib").exists():
            parser.error("Train first: python -m movie_recommender.train_models")
    content = ContentRecommender.load(args.models_dir / "content.joblib")
    collaborative = CollaborativeRecommender.load(args.models_dir / "collaborative.joblib")
    popularity = PopularityRecommender.load(args.models_dir / "popularity.joblib")

    similar = content.get_similar_movies(args.movie_id, args.n)
    assert args.movie_id not in set(similar["movieId"])
    seed_title = content.movies_.set_index("movieId").loc[args.movie_id, "title"]
    print(f"\nSimilar to {seed_title} (movieId={args.movie_id}):")
    print(similar.to_string(index=False))

    liked = args.liked_movie_ids or [args.movie_id]
    profile = content.get_profile_recommendations(liked, args.n)
    assert set(liked).isdisjoint(profile["movieId"])
    print(f"\nProfile recommendations for liked movies {liked}:")
    print(profile.to_string(index=False))

    recommended = collaborative.recommend_for_user(args.user_id, args.n)
    seen = collaborative.get_watched_movies(args.user_id)
    assert set(recommended["movieId"]).isdisjoint(seen)
    assert recommended["score"].between(0.5, 5).all()
    print(f"\nSVD recommendations for user {args.user_id} ({collaborative.backend_}, {len(seen)} watched excluded):")
    print(recommended.to_string(index=False))
    print(f"Predicted rating for user {args.user_id}, movie {args.movie_id}: "
          f"{collaborative.predict_rating(args.user_id, args.movie_id):.3f}/5")

    print(f"\nPopularity baseline (also excluding user {args.user_id}'s watched movies):")
    print(popularity.recommend(args.n, exclude_movie_ids=seen).to_string(index=False))
    print("\nSmoke test passed: loaded all models; excluded seed, liked and watched movies.")


if __name__ == "__main__":
    main()
