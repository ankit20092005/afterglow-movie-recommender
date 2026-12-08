# Resume and interview copy

## Three resume bullets

- Built an end-to-end hybrid movie recommender over **100,836 ratings, 9,742 movies and 610 users**, combining TF-IDF content profiles with SVD and delivering favorite-based cold-start onboarding through FastAPI and Streamlit.
- Increased offline top-10 catalog coverage to **9.65% (940 movies)** versus **0.65% (63 movies)** for popularity—**14.9× broader coverage**—while documenting the tradeoff in NDCG@10 (**0.0254 vs. 0.0680**).
- Evaluated four recommendation approaches using a temporal holdout of **19,774 ratings**, reducing rating RMSE by **12.6% with SVD versus popularity (0.8897 vs. 1.0185)**; added Docker packaging and automated pytest CI.

These describe measured offline results, not production engagement or latency
gains. The RMSE improvement belongs to **SVD**, not the hybrid. Hybrid NDCG@10
did not improve over popularity, so an NDCG uplift claim would be inaccurate.

## 60-second interview explanation

“I built Afterglow to recommend movies even when a viewer or film has little
rating history. It uses about 101,000 MovieLens ratings across 9,742 movies.
The collaborative model learns preferences from other users, while TF-IDF
captures similarity between movie attributes. I chose a hybrid because these
signals cover different gaps: new users select three to five favorites, new
movies use content, and users with more history receive more collaborative
weight. The website explains each pick and updates the content profile when
someone rates a film. I evaluated four approaches with per-user chronological
splits, tuned alpha on validation data, and kept test interactions out of
training. SVD reduced RMSE by 12.6% versus popularity. The hybrid covered 14.9
times as many movies, but popularity ranked better. That result exposed the
limits of genre-only features and motivates richer metadata and separate
cold-start evaluation before an A/B test.”

## Metric provenance

Source: [comparison.csv](../reports/evaluation/comparison.csv) and
[protocol.json](../reports/evaluation/protocol.json), using Surprise SVD.

```text
SVD RMSE reduction = (1 - 0.8897055043 / 1.0185076840) × 100 = 12.6462%
Coverage ratio = 940 / 63 = 14.9206×
Hybrid NDCG change vs popularity = (0.0253713036 / 0.0679885113 - 1) × 100
                                 = -62.6830% (not an uplift)
```

Ranking metrics cover 587 users with relevant test items; 23 users have none.
The current benchmark's content features are 19 genre tokens, with no TMDB
overviews. All users retain training history, so aggregate ranking results do
not establish cold-user accuracy. The web application's feedback policy and
the optional SciPy fallback require their own evaluation before claiming gains.
