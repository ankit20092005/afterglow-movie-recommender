"""Print existing-user, onboarding and favorite-based recommendation examples."""

import sys

from movie_recommender.hybrid import OnboardingRequired, recommend


def main() -> None:
    """Load the evaluated model; show explanations and the per-movie blend weight."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    columns = ["movieId", "title", "score", "alpha", "is_new_movie", "reason"]
    print("Existing user 1:")
    print(recommend(user_id=1, n=5)[columns].to_string(index=False))
    print("\nNew user, before choosing favorites:")
    try:
        recommend()
    except OnboardingRequired as error:
        print(error)
    print("\nNew user after choosing Toy Story, The Shawshank Redemption and Star Wars:")
    cold = recommend(liked_movie_ids=[1, 318, 260], n=5)
    assert cold["alpha"].eq(0).all()
    assert set(cold["movieId"]).isdisjoint({1, 318, 260})
    print(cold[columns].to_string(index=False))


if __name__ == "__main__":
    main()
