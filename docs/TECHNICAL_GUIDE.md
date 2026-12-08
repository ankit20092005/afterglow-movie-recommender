> Detailed implementation notes from Parts 1-4. For current Docker, CI and hosting instructions, see [README](../README.md) and [Deployment](DEPLOYMENT.md).

# Hybrid movie recommendation system

A runnable, beginner-friendly foundation using MovieLens and TMDB. It downloads
and validates the source tables, enriches the catalog with a resumable API cache,
creates modeling-ready CSVs, and explores the dataset in an executable notebook.
FastAPI and Streamlit power Afterglow, a complete movie discovery website. Reusable content,
collaborative and popularity models support recommendation queries and joblib
persistence. Collaborative filtering uses Surprise with an automatic sparse SVD fallback.

The project now includes adaptive hybrid blending, cold-start onboarding,
recommendation explanations and a chronological evaluation against three baselines.
Choose 3–5 favorite movies, explore personalized poster rows, and rate films to
refresh your recommendations. Each browser session has its own profile and feedback.

## Project structure

```text
recommendation/
├── data/
│   ├── raw/ml-latest-small/        # Unmodified CSVs, source README, download hash
│   ├── interim/tmdb_cache.sqlite3  # Durable per-TMDB-ID metadata cache
│   └── processed/                 # Modeling inputs and quality report
├── notebooks/
│   ├── 01_movielens_eda.ipynb      # Six EDA sections with charts and insights
│   └── figures/                   # PNG exports created by the notebook
├── src/movie_recommender/
│   ├── config.py                  # Paths and .env loading
│   ├── data.py                    # Download and load all four MovieLens tables
│   ├── tmdb.py                    # API client, retries and SQLite cache
│   ├── preprocess.py              # Cleaning, safe joins and feature text
│   ├── pipeline.py                # One-command data preparation
│   ├── content.py                 # TF-IDF movie and liked-profile recommendations
│   ├── collaborative.py           # Surprise / SciPy SVD, rating prediction and ranking
│   ├── popularity.py              # IMDb-style weighted-rating baseline
│   ├── model_utils.py             # Validation, ranking and save/load helpers
│   ├── train_models.py            # Train and save all three models
│   ├── hybrid.py                  # Adaptive blend, cold starts and explanations
│   ├── evaluation.py              # Time splits and ranking metric calculations
│   ├── evaluate.py                # Validation tuning and final test benchmark
│   └── web_service.py             # Serving adapter, isolated profiles and SQLite ratings
├── api/main.py                    # FastAPI startup, recommendations, ratings and catalog
├── app/
│   ├── streamlit_app.py           # Website entry point
│   ├── ui.py                      # Onboarding, poster cards, ratings and homepage
│   ├── client.py                  # API requests and friendly errors
│   └── styles.css                 # Responsive Afterglow theme
├── .streamlit/config.toml         # Theme and local Streamlit settings
├── models/                       # Trained .joblib files and training summary
├── tests/                        # Offline tests using small fixtures/mocked HTTP
├── scripts/
│   ├── create_notebook.py         # Rebuild the notebook source if desired
│   ├── demo_recommendations.py    # Load models and print base-model smoke tests
│   ├── demo_hybrid.py             # Known-user and favorite-based onboarding examples
│   └── smoke_website.py           # Optional desktop/mobile browser walkthrough
├── reports/evaluation/           # Comparison table, validation chart and protocol
├── reports/website/              # Screenshots from the browser walkthrough
├── requirements.txt              # Complete base environment
├── requirements-surprise.txt     # Optional compiled dependency
├── requirements-browser.txt      # Optional Playwright browser checks
├── pyproject.toml                # Editable package and CLI configuration
├── .env.example                  # Credential template; real .env is ignored
└── .gitignore                    # Excludes secrets, downloaded data and models
```

## 1. Install

Use Python 3.10 or newer. Run commands **from this project directory**. The direct
virtual-environment commands below avoid Windows activation-policy issues.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e .
```

On macOS/Linux, replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.
The editable install makes `movie_recommender` importable from notebooks and apps
without copying source files. Dependency ranges allow pip to choose wheels
compatible with the Python version being used.

Optionally install Surprise:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-surprise.txt
```

If this installation fails, continue: the base requirements already include
NumPy, SciPy and scikit-learn. `fit_collaborative(..., backend="auto")` also falls
back when Surprise cannot import because of a binary incompatibility. Keeping
Surprise separate means a compiler error does not abort the entire setup.

## 2. Download, load and clean MovieLens

```powershell
.\.venv\Scripts\python.exe -m movie_recommender.pipeline --skip-tmdb
```

The first run needs internet to download the small official MovieLens archive.
Later runs reuse complete local files. It loads **ratings, movies, links and tags**,
preserves the original dataset README and records a SHA-256 archive fingerprint.
Use `--force-download` only when you intentionally want a fresh snapshot.

Outputs:

- `data/processed/movies_metadata.csv`: one row per catalog movie.
- `data/processed/ratings_clean.csv`: one row per user/movie pair with UTC timestamps.
- `data/processed/data_quality.json`: row counts, sparsity and metadata coverage.

`--skip-tmdb` still uses previously cached TMDB metadata. On an ordinary run
without credentials, the pipeline logs a warning and uses the local cache only.
It never invents cast, overviews, keywords or poster paths.

Load the raw tables in Python:

```python
from movie_recommender.data import download_movielens, load_movielens

data = load_movielens(download_movielens())
print(data.ratings.head())
print(data.movies.head())
print(data.links.head())
print(data.tags.head())
```

## 3. Add TMDB enrichment

Get a credential from your [TMDB account API settings](https://www.themoviedb.org/settings/api).
The client supports a v3 API key or a Bearer API Read Access Token, following
[TMDB application authentication](https://developer.themoviedb.org/docs/authentication-application).

```powershell
Copy-Item .env.example .env
```

Edit `.env` locally and fill **one** credential:

```dotenv
TMDB_API_KEY=your_v3_api_key
# Or: TMDB_ACCESS_TOKEN=your_api_read_access_token
TMDB_REQUEST_INTERVAL=0.25
```

You can instead set `TMDB_API_KEY` in your operating-system environment. Existing
environment variables take precedence over `.env`. Real credentials and cached
data are excluded from version control; exception messages do not print keys.

Start with a small live check, then resume the full catalog:

```powershell
.\.venv\Scripts\python.exe -m movie_recommender.pipeline --limit 10
.\.venv\Scripts\python.exe -m movie_recommender.pipeline
```

The limit counts **uncached unique TMDB IDs**, not output rows. Even a limited run
writes the complete catalog and marks remaining records `not_requested`.

For each available `links.csv` TMDB ID, the client calls
`GET /3/movie/{tmdbId}?append_to_response=credits,keywords` and extracts:

- `overview` and `poster_path` from the movie details.
- `cast`: the first five distinct actors by billing order.
- `director`: all crew members whose job is `Director` (including co-directors).
- `keywords`: names from the appended keywords response.
- `release_date`: used as a fallback when the MovieLens title has no year.

The [append-to-response mechanism](https://developer.themoviedb.org/docs/append-to-response)
combines details, credits and keywords in one HTTP request. SQLite commits after
each result, so rerunning after Ctrl+C resumes from completed work. Movies sharing
a TMDB ID also share the same cache entry. Language is part of the cache key.

Cache and failure behavior:

| Situation | Behavior |
| --- | --- |
| Successful fetch | Cache indefinitely; do not request again on subsequent runs |
| Missing TMDB ID | Keep movie, mark `missing_id`, make no request |
| HTTP 404 | Cache `not_found`; keep movie and blank metadata |
| HTTP 429 | Respect `Retry-After` (seconds or HTTP date), then retry |
| Timeout, 408, 5xx, malformed/partial JSON | Retry with exponential backoff and jitter |
| Retries exhausted | Record `error`, continue other movies, retry this ID on a later run |
| HTTP 401/403 | Stop immediately with a credential message |

There are at most five attempts per ID per run. Completed results are fetched
once under normal operation; retries or a crash before the database commit can
repeat a request. No software client can guarantee exactly-once HTTP delivery.
The cache has no automatic expiry. For an intentional full metadata refresh,
use a new cache path, for example `--cache-path data/interim/tmdb_refresh.sqlite3`.

The default 0.25-second interval is a conservative client policy, not a promised
service limit. A first full enrichment can take 40 minutes or more; later runs
reuse the cache. TMDB asks clients to respect changing limits and 429 responses
in its [rate-limit guidance](https://developer.themoviedb.org/docs/rate-limiting).

## 4. Explore the notebook

```powershell
.\.venv\Scripts\python.exe -m jupyterlab notebooks/01_movielens_eda.ipynb
```

Choose the project environment's Python kernel, then **Run All**. The notebook
shows rating distribution, user activity, movie popularity, sparsity, top genres
and movies per release year. Each chart has a Markdown insight beneath it;
numeric observations are calculated from the loaded data. PNG charts are saved
under `notebooks/figures/`.

To execute without a browser:

```powershell
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_movielens_eda.ipynb
```

The notebook does not need TMDB access. Rebuilding with
`python scripts/create_notebook.py` overwrites notebook source and clears outputs;
only do that when deliberately regenerating it.

## 5. Modeling-ready schema

| Columns | Meaning / missing-value policy |
| --- | --- |
| `movieId` | Unique MovieLens key; join ratings on this, never on titles |
| `imdbId`, `tmdbId` | IMDb stays a string with leading zeros; TMDB is a nullable integer |
| `title`, `clean_title`, `year` | Original title, title without terminal year, nullable release year |
| `genres` | JSON array; unknown genre becomes `[]` |
| `overview`, `poster_path`, `release_date` | TMDB strings; unavailable values are empty strings |
| `cast`, `director`, `keywords`, `tags` | JSON arrays; missing lists become `[]` |
| `rating_count`, `rating_mean` | Full-dataset summaries for EDA; unrated movie count is 0, mean is null |
| `tmdb_status`, `tmdb_fetched_at` | Provenance and coverage; `ok`, `not_found`, `missing_id`, `not_requested` or `error` |
| `has_tmdb_metadata`, `has_overview` | Separate flags because a valid TMDB record can lack a description |
| `content_text` | Lowercased title/overview plus genre, cast, director, keyword and tag tokens |

Multi-word entities are joined with underscores (e.g. `tom_hanks`) so TF-IDF
can treat a person as one token. Tags are whitespace-normalized, lowercased and
deduplicated. Do not deduplicate by title: remakes and similarly named movies
need separate IDs. Duplicate user/movie ratings retain the latest timestamp.

```python
import json
from sklearn.feature_extraction.text import TfidfVectorizer
from movie_recommender.config import METADATA_PATH
from movie_recommender.preprocess import load_metadata

movies = load_metadata(METADATA_PATH)  # Keeps empty strings and nullable IDs intact.
print(json.loads(movies.iloc[0]["cast"]))
vectorizer = TfidfVectorizer(stop_words="english", max_features=30_000)
content_matrix = vectorizer.fit_transform(movies["content_text"])
print(content_matrix.shape)
```

`ratings_clean.csv` remains separate because user–movie interactions have a
different row grain than movie metadata. Combining them into one row per movie
would discard the information required for collaborative filtering.

## 6. Part 2: train and use the base models

Train from the two cleaned CSVs; no TMDB request is made:

```powershell
.\.venv\Scripts\python.exe -m movie_recommender.train_models
.\.venv\Scripts\python.exe scripts/demo_recommendations.py --user-id 1 --movie-id 1 --liked-movie-ids 1 3114 --n 5
```

The first command saves `models/content.joblib`, `collaborative.joblib` and
`popularity.joblib`. The second loads them in a separate process and prints
recommendations for Toy Story, a two-movie liked profile and user 1, plus the
popularity baseline. Its assertions check that seed, liked and watched movies
are excluded. `models/training_summary.json` records input hashes, package
versions, feature coverage, the chosen backend and popularity parameters.

**How the content model works (four lines):**

1. Combine genres, keywords, directors, top-five cast and overview into one text per movie.
2. Turn that text into a sparse TF-IDF vector, preserving full names as single tokens.
3. Rank other movies by cosine similarity to a seed movie or the average of unique liked-movie vectors.
4. Exclude seed/liked movies and zero-similarity candidates; more detailed metadata gives more specific matches.

**How the collaborative model works (four lines):**

1. Learn user and movie latent factors plus biases from observed training ratings with Surprise SVD.
2. Predict ratings from those factors; unavailable Surprise imports select the sparse residual-SVD fallback.
3. Score catalog movies and recommend the highest predictions, excluding every movie in the user's training history.
4. Unknown users/items receive the backend's available bias/global-mean estimates instead of personalized factors.

**How the popularity model works (four lines):**

1. Calculate each movie's training rating count `v`, its average `R`, and the global rating mean `C`.
2. Compute `WR = (v / (v + m)) * R + (m / (v + m)) * C`, following the [IMDb chart formula](https://help.imdb.com/article/imdb/track-movies-tv/faq-for-imdb-votes/G67Y87TFYYP6TWAV).
3. The prior weight `m` pulls low-count movies towards `C`, reducing the advantage of a single perfect rating.
4. Rank eligible movies by WR; by default `m` is the 90th percentile of positive training counts and eligibility requires `v >= m`.

Here `C` is the mean of all **rating observations supplied to fit**, and `m` is
chosen for MovieLens, not IMDb's vote threshold. Use `PopularityRecommender(min_votes=20)`
or CLI `--min-votes 20` to select it explicitly. `recommend(eligible_only=False)`
applies shrinkage without the eligibility filter; unrated movies then receive `C`.
The baseline always recomputes statistics from the supplied ratings and ignores
the full-dataset averages in metadata.

All recommendation tables contain `movieId`, `title` and `score`; popularity also
includes `rating_count` and `rating_mean`. Scores are cosine similarity (0–1)
for content and ratings (0.5–5) for the other models. Ties break by ascending
movie ID, and `n` is an upper bound; `n=0` returns an empty table.

```python
import pandas as pd
from movie_recommender.config import METADATA_PATH, MODELS_DIR, PROCESSED_DIR
from movie_recommender.preprocess import load_metadata
from movie_recommender.content import ContentRecommender
from movie_recommender.collaborative import CollaborativeRecommender
from movie_recommender.popularity import PopularityRecommender

movies = load_metadata(METADATA_PATH)
ratings = pd.read_csv(PROCESSED_DIR / "ratings_clean.csv")

content = ContentRecommender().fit(movies)
print(content.get_similar_movies(movie_id=1, n=5))
print(content.get_profile_recommendations(liked_movie_ids=[1, 3114], n=5))

collaborative = CollaborativeRecommender(backend="auto", n_factors=50).fit(ratings, movies)
print(collaborative.predict_rating(user_id=1, movie_id=318))
print(collaborative.recommend_for_user(user_id=1, n=5))

popularity = PopularityRecommender().fit(ratings, movies)
print(popularity.recommend(n=5, exclude_movie_ids=collaborative.get_watched_movies(1)))

# All three expose the same save/load interface.
content.save(MODELS_DIR / "content.joblib")
collaborative.save(MODELS_DIR / "collaborative.joblib")
popularity.save(MODELS_DIR / "popularity.joblib")
content = ContentRecommender.load(MODELS_DIR / "content.joblib")
collaborative = CollaborativeRecommender.load(MODELS_DIR / "collaborative.joblib")
popularity = PopularityRecommender.load(MODELS_DIR / "popularity.joblib")
```

Artifacts include the fitted text transform, sparse vectors or latent factors,
catalog ID mappings, seen-movie history and popularity statistics. Load only
trusted joblib files in a compatible Python/package environment. Changing the
metadata or ratings does not change saved models; rerun training to update them.

Content uses a newly constructed `feature_text_` from the five requested fields;
the Part 1 `content_text` containing titles/tags is not used by this model.
`get_profile_recommendations` deduplicates liked IDs and takes their arithmetic
mean before cosine normalization. Unknown movie IDs raise `KeyError`; an empty
profile or a profile containing only zero-feature movies raises `ValueError`.
Movies with no content are retained in the catalog but cannot be content matches.
Only one similarity vector is computed per query, avoiding a dense all-pairs matrix.

**Current data limitation:** TMDB fields are still empty in this workspace.
The saved content model therefore uses only genres (19 features), and identical
genre sets can tie at 1.0. The demo returns Antz, Toy Story 2 and other animated
movies for Toy Story; the scores indicate shared features, not measured relevance.
Add your TMDB credential, rerun the data pipeline, then retrain for richer matches.

The training command defaults to all supplied ratings for a usable local demo.
This is **not held-out evaluation**. Use `--ratings path/to/train_ratings.csv`
for a training split, `--backend scipy` to force the fallback, and
`--output-dir models/experiment` to keep a separate experiment. The existing
low-level `fit_collaborative` API remains available for evaluation code:

```python
import numpy as np
import pandas as pd
from movie_recommender.config import PROCESSED_DIR
from movie_recommender.collaborative import fit_collaborative

ratings = pd.read_csv(PROCESSED_DIR / "ratings_clean.csv").sort_values("timestamp")
cutoff = int(0.8 * len(ratings))
train, test = ratings.iloc[:cutoff], ratings.iloc[cutoff:]
model = fit_collaborative(train, backend="auto", n_factors=50)
predicted = np.array([model.predict(row.userId, row.movieId) for row in test.itertuples()])
rmse = np.sqrt(np.mean((test["rating"].to_numpy() - predicted) ** 2))
print(model.backend, "Temporal holdout RMSE:", rmse)
```

Use `backend="scipy"` to force the fallback or `backend="surprise"` to require
Surprise. The fallback stores a SciPy sparse matrix of rating residuals after
regularized user/item biases, then fits scikit-learn's `TruncatedSVD`. Unknown
users/items receive available bias estimates or the global mean; predictions
are clipped to 0.5–5.0. It avoids a dense user-by-movie allocation.

Surprise's SVD learns factors on observed ratings; zero-filled residual SVD has
a different objective. Treat them as separate baselines, not interchangeable
algorithms with identical accuracy. The example is an evaluation starter, not
a measured performance claim or a tuned hybrid recommender.

**Avoid leakage:** the exported rating statistics and tags describe the full
dataset. Split first, compute popularity from training ratings only, filter user
tags by the training timestamp, and fit transforms for your evaluation setting.
Current TMDB metadata is not a historical snapshot. Keep final test data separate
from blend-weight tuning. For recommendations, also evaluate Recall@K/NDCG@K and
catalog coverage, and filter movies already seen by each user.

## 7. Run the website, API and tests

The current workspace already contains the prepared catalog and
`models/hybrid.joblib`; no retraining or TMDB key is needed to start the website.
For a fresh checkout, install the environment in section 1, prepare the data in
section 2 (with optional enrichment in section 3), and run
`python -m movie_recommender.evaluate` using that environment
to produce the hybrid artifact. Only load model files you created or trust.

Start the backend in **terminal 1** (PowerShell):

```powershell
Set-Location 'C:\Users\Ankit Haldar\Desktop\recommendation'
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Start the website in **terminal 2**:

```powershell
Set-Location 'C:\Users\Ankit Haldar\Desktop\recommendation'
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open **<http://127.0.0.1:8501>**. Pick 3–5 favorites and optional genres, then
choose **Find my next movie**. The homepage shows personalized picks, a
**Because you watched …** row, and genre favorites. Every card has an explanation
and a five-star rating control. Search from the homepage to rate any catalog
movie, or use **Edit my favorites** to change your starting preferences. Mobile
poster rows support horizontal scrolling. Stop either server with **Ctrl+C** in
its terminal.

The API loads the catalog and saved hybrid bundle once during startup, per
process. Streamlit requests predictions over HTTP and never reloads the models.
`MOVIE_API_URL` and `API_CORS_ORIGINS` can be customized in `.env`; their local
defaults are shown in `.env.example`. CORS permits the local Streamlit origins.
Missing model assets produce a friendly unavailable message and an HTTP 503
health response. Restart the API after replacing model or metadata files.

### API contract

Interactive documentation: <http://127.0.0.1:8000/docs>.

| Endpoint | Input | Response |
| --- | --- | --- |
| `GET /movies/search` | `q`, optional `limit` (1–100), `offset` | Matching `items` and `total` |
| `POST /recommend` | `user_id` or 3–5 unique `liked_movie_ids`; optional `favorite_genres`, `n` (1–30) | `session_id`, recommendation `items`, `because`, `genre_rows`, saved `ratings` |
| `POST /rate` | Integer `movie_id` and `rating` (1–5); `X-Session-ID` header | Saved rating and this visitor's current ratings |
| `GET /movie/{id}` | MovieLens movie ID | Movie details |
| `GET /genres` | None | Available genres |
| `GET /health` | None | Ready status; HTTP 503 if assets could not load |

Recommendation cards return `movie_id`, `title`, `year`, `genres`, `poster_url`,
`predicted_score`, `reason`, `overview`, `cast`, and `directors`. A predicted score
is a **0–1 ranking score**, not a predicted star rating or a probability. Search
and detail responses leave the score and reason null because no profile was
provided. The website displays explanations and hides numerical model scores.
Real artwork uses the TMDB poster path; missing artwork uses local illustrated
covers. The current catalog has no TMDB posters yet.

Example using PowerShell, while the API is running:

```powershell
$movieApi = 'http://127.0.0.1:8000'
Invoke-RestMethod "$movieApi/movies/search?q=toy"
$profile = Invoke-RestMethod -Method Post -Uri "$movieApi/recommend" `
  -ContentType 'application/json' `
  -Body '{"liked_movie_ids":[1,260,2571],"favorite_genres":["Sci-Fi"],"n":5}'
$viewerHeaders = @{ 'X-Session-ID' = $profile.session_id }
$profile.items | Select-Object movie_id,title,predicted_score,reason
Invoke-RestMethod -Method Post -Uri "$movieApi/rate" -Headers $viewerHeaders `
  -ContentType 'application/json' -Body '{"movie_id":32,"rating":5}'
$refreshed = Invoke-RestMethod -Method Post -Uri "$movieApi/recommend" `
  -Headers $viewerHeaders -ContentType 'application/json' -Body '{"n":5}'
$refreshed.items | Select-Object movie_id,title,reason
```

To inspect an existing MovieLens user, start a separate profile with
`{"user_id":1,"n":10}`. MovieLens IDs are demonstration profiles, not login
credentials. A new or unknown user must supply favorites. Keep the returned
session ID and send it on later requests; the UI does this automatically.
Invalid fields receive HTTP 422, missing movies/sessions receive 404, and trying
to switch a session's MovieLens identity receives 409. Errors contain a friendly
`detail.message`; server tracebacks stay in server logs.

### How feedback changes recommendations

The Streamlit browser session stores its session ID and ratings. The API keeps
preferences and ratings in `data/interim/web_sessions.sqlite3`, so feedback
survives an API restart. This is an anonymous local demo: reconnecting with a new
Streamlit browser session starts fresh onboarding, without an account or login.

Four-star feedback adds a movie to the content profile with weight 1; five-star
feedback uses weight 2. Ratings of 1–3 remove the movie from the positive profile.
All rated movies are excluded from subsequent recommendation rows. Saving a
rating invalidates the current homepage data and immediately calls `/recommend`
again. Re-rating replaces the old value, and different visitors cannot change
each other's preferences or the shared model state.

Existing MovieLens users keep the fitted SVD scores and adaptive hybrid blend.
New visitors use content recommendations; their collaborative factors are not
trained online. This serving adapter updates the content profile only. Offline
evaluation results in section 8 remain a benchmark of the fitted hybrid, not a
claim about the accuracy of this new interactive feedback policy. Website
ratings never enter the benchmark's training or held-out data.

### Verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Validated in this workspace on Python 3.13.7: **64 tests passed**. Coverage
includes data preparation, both collaborative backends, ranking metrics,
model persistence, API validation/CORS, startup loading, session isolation,
feedback replacement, restart persistence, and the Streamlit onboarding/rating/
error flows. Tests use tiny fixtures and mocked HTTP; no TMDB key or running
server is needed. The runner emitted one upstream Starlette/httpx deprecation
warning. Earlier checks also executed all notebook cells and rendered six charts.

An optional real-browser check walks through onboarding, recommendation rows,
five-star feedback, empty search and mobile layout, using the running local
servers above:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-browser.txt
.\.venv\Scripts\python.exe -m playwright install chromium
.\.venv\Scripts\python.exe scripts/smoke_website.py
```

Desktop and mobile browser checks passed. Screenshots are saved under
`reports/website/`. Both Surprise 1.1.5 and the sparse SVD fallback previously
trained successfully on the real MovieLens training split.

The downloaded snapshot has 9,742 catalog movies, 100,836 ratings, 610 users and
3,683 tag applications. The generated CSV currently has MovieLens content only:
no TMDB credential was configured during setup. TMDB behavior was verified with
mock responses; live enrichment still requires your credential and a pipeline run.

## 8. Part 3: adaptive hybrid and evaluation

```powershell
.\.venv\Scripts\python.exe -m movie_recommender.evaluate
.\.venv\Scripts\python.exe scripts/demo_hybrid.py
```

The benchmark fits fresh models from the CSVs. It never loads the Part 2 models
trained on the full dataset. It saves `models/hybrid.joblib`, fitted on
**train + validation only**, so its behavior corresponds to the evaluated system.
Existing `content.joblib`, `collaborative.joblib` and `popularity.joblib` are unchanged.

```python
from movie_recommender.hybrid import recommend, OnboardingRequired

print(recommend(user_id=1, n=10))
print(recommend(liked_movie_ids=[1, 318, 260], n=10))

try:
    recommend()  # A new user has no preference signal yet.
except OnboardingRequired as error:
    print(error)  # Ask the user to select 3–5 distinct favorites, then call again.
```

Each result includes `score`, `collaborative_score`, `content_score`, effective
`alpha`, `is_new_movie`, `reason` and `source_movie_id` alongside the title/ID.
The direct class API is also available via `HybridRecommender.load(...)` or
`HybridRecommender(...).fit(training_ratings, movies)`.

### Blend and cold-start behavior

```text
collaborative_score = clip((predicted_rating - 0.5) / 4.5, 0, 1)
content_score       = cosine(average_liked_vector, candidate_vector)  # 0 to 1
user_alpha          = alpha_max * rating_count / (rating_count + 50)
final_score         = user_alpha * collaborative_score + (1 - user_alpha) * content_score
```

The score ranges are fixed by the rating scale and cosine; test-set extrema
never enter normalization. The validation grid tunes `alpha_max`, the ceiling
in the adaptive policy, rather than assigning every user an identical weight.
For a ceiling of 0.8, 5 ratings yield alpha 0.073, 50 yield 0.4, and 500 yield 0.727.

- A new user (unknown ID or `None`) must choose 3–5 distinct favorites. The SVD
  backend is not called, and every recommendation uses alpha zero.
- A new movie means zero ratings in the fitted training data. Its effective
  alpha is zero, even for experienced users. Its metadata must be in the catalog;
  rerun fitting when adding catalog rows.
- Existing users' profiles average movies they rated at least 4 stars. Explicit
  `liked_movie_ids` override that profile. All fitted history and supplied
  favorites are excluded from recommendations.
- With no usable liked-content profile, an existing user receives SVD scores
  for rated movies. Zero-score candidates are not returned. Unknown favorites,
  empty cold-user profiles and missing metadata produce actionable errors.
- The explanation identifies the most similar **liked** history movie by cosine.
  If there is no positive content match, it says the result is based on past-rating
  patterns. This is a content rationale, not a causal explanation of SVD factors.

### Evaluation protocol and leakage controls

1. Split each user's timestamps near 60% train / 20% validation / 20% test. Keep
   all ratings sharing a timestamp together, so each user's splits have strict
   time ordering. The actual counts are recorded in `protocol.json`.
2. Fit every base model on training ratings. TF-IDF vocabulary and IDF use only
   movies rated in that split; the frozen transform then represents the remaining
   known catalog. Neither user tags nor precomputed metadata rating statistics
   enter features, popularity calculations, profiles, counts or alpha weights.
3. Evaluate eleven alpha ceilings from 0 through 1 on validation NDCG@10. Select
   the best value, breaking ties toward the lower ceiling, and save the selection
   before evaluating test data.
4. Content cosine and hybrid blend scores are ranking scores, not star ratings.
   Fit monotone isotonic score-to-rating mappings on validation predictions for
   their RMSE columns. Freeze those mappings and the chosen alpha, refit base
   models on train+validation, then evaluate the untouched test set.
5. Report native rating RMSE for Popularity/SVD, calibrated rating RMSE for
   Content/Hybrid, and ranking metrics using the original ranking scores.
   Calibration is learned before refitting; a score-distribution shift after
   refitting may affect calibration accuracy, but no test labels enter it.

Ranking uses the **full catalog minus each user's fitted history**, with no
sampled negatives and no knowledge of which items have held-out ratings when
constructing candidates. All baselines share this catalog; popularity uses
weighted-rating scores without its optional minimum-vote eligibility filter.
Relevance is a held-out rating of at least 4. Precision divides by 10 even when
fewer results are returned; recall divides by the number of relevant held-out
movies; NDCG uses binary gains and log2 discounts. Metrics are macro-averaged
over users with at least one positive held-out item. Users with no positive
items are counted in the report and still included in RMSE.

Coverage is the number of distinct movies recommended to that same ranking
cohort divided by the entire catalog size. A paired user-bootstrap interval
describes uncertainty in Hybrid-minus-SVD NDCG; it is not used for tuning.

This is an offline **per-user temporal holdout with a fixed known catalog**.
Training events from one user can occur later in calendar time than another
user's test events, and movie release availability is not simulated. It is
therefore not a global historical deployment replay. All dataset users retain
training history, so aggregate metrics do not measure cold-user quality; cold
starts are verified with separate behavioral tests. TMDB metadata added later
is not guaranteed to be historically available at the rating timestamp.

Outputs:

- [Comparison and five-line summary](../reports/evaluation/REPORT.md)
- [Comparison CSV](../reports/evaluation/comparison.csv)
- [Validation alpha chart](../reports/evaluation/alpha_tuning.png)
- [Alpha grid scores](../reports/evaluation/alpha_tuning.csv)
- [Protocol and data fingerprints](../reports/evaluation/protocol.json)
- `reports/evaluation/test_metrics_per_user.csv` for metric auditing.
- `reports/evaluation/splits/` contains reproducible splits and per-pair predictions;
  these derived data files are excluded from Git.

Use `--backend scipy` to benchmark the fallback, or `--output-dir` and
`--model-path` to preserve a separate experiment. Report the actual backend:
Surprise SVD and residual TruncatedSVD have different training objectives.

## Sources and attribution

- Dataset and download: [GroupLens MovieLens latest](https://grouplens.org/datasets/movielens/latest/).
  Keep the downloaded `README.txt`; its [dataset description and terms](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html)
  describe the snapshot and permitted uses.
- Dataset citation: F. Maxwell Harper and Joseph A. Konstan (2015),
  [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872).
- Enrichment: [TMDB movie details](https://developer.themoviedb.org/reference/movie-details),
  [credits](https://developer.themoviedb.org/reference/movie-credits), and
  [keywords](https://developer.themoviedb.org/reference/movie-keywords).
- The local app includes the TMDB attribution notice. Before public deployment,
  add an approved TMDB logo to its Credits section as described in
  [TMDB attribution guidance](https://developer.themoviedb.org/docs/faq).

Publish the code and reproducible commands for your portfolio; downloaded data,
metadata caches and model artifacts stay out of Git by default.
