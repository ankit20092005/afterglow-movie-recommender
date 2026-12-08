# MovieLens hybrid evaluation

| Model | RMSE ↓ | Precision@10 ↑ | Recall@10 ↑ | NDCG@10 ↑ | Coverage ↑ |
|---|---:|---:|---:|---:|---:|
| Popularity | 1.0185 | 0.0537 | 0.0455 | 0.0680 | 0.65% |
| Content | 1.0617 | 0.0075 | 0.0100 | 0.0105 | 9.59% |
| SVD | 0.8897 | 0.0296 | 0.0258 | 0.0372 | 2.38% |
| Hybrid | 0.9703 | 0.0218 | 0.0122 | 0.0254 | 9.65% |

Evaluated 19,774 ratings for RMSE and 587 users with at least one >=4-star test movie for ranking; 23 users have no positive test items.

Content and Hybrid RMSE use a validation-fitted isotonic rating estimator. Their ranking metrics use the original cosine/blended scores. Popularity and SVD use native rating estimates.

![Validation metrics versus alpha ceiling](alpha_tuning.png)

## Five-line summary

1. Validation selected alpha_max=1.00; the final mean user weight is 0.557, with content-only cold starts.
2. Popularity has the highest test NDCG@10 (0.0680); Hybrid minus SVD is -0.0119 (user-bootstrap 95% CI -0.0189 to -0.0049).
3. SVD has the lowest RMSE (0.8897); Content/Hybrid use validation-only score-to-rating calibration.
4. Hybrid recommends 940 unique movies (9.65% catalog coverage), versus 2.38% for SVD.
5. This snapshot has 19 content features and 0 overviews; results are an offline per-user holdout, not a cold-user or global-time benchmark.

## Reproduction and protocol

Run `python -m movie_recommender.evaluate` from the project root.

Strict per-user timestamp-group split near 60/20/20. Tune on validation NDCG@10, freeze calibrators, refit all base models on train+validation, and evaluate test once. See protocol.json and selected_config.json for the full audit.

The known catalog is fixed; TF-IDF vocabulary/IDF use training movie IDs only. No user tags or full-data popularity statistics are features. This protocol does not prevent cross-user calendar-time overlap and does not model movie release availability; it is not a historical deployment replay.

Cold-user onboarding and new-movie overrides are unit tested. All MovieLens users have training history, so these aggregate metrics do not establish cold-user quality. Current TMDB metadata, if later added, is not a historical snapshot.

Metric definitions: [Recommenders evaluation documentation](https://recommenders-team.github.io/recommenders/evaluation.html). Rating calibration: [scikit-learn IsotonicRegression](https://scikit-learn.org/stable/modules/generated/sklearn.isotonic.IsotonicRegression.html).
