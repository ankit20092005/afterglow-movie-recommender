# Afterglow — Hybrid Movie Recommender

**An end-to-end recommendation project: data preparation, modeling, temporal evaluation, and an interactive website.**

Discover movies from Bollywood, Bengali cinema, and the wider MovieLens catalog.
Built with Python, pandas, scikit-learn, Surprise, FastAPI, and Streamlit.

[Run locally](#run-locally) · [Docker](#run-with-docker) · [Evaluation](#evaluation-results) · [Deployment](docs/DEPLOYMENT.md)

## Problem

Movie discovery must work both for returning viewers with rating histories and for new viewers or movies with no interactions. Collaborative filtering learns shared preferences but struggles with these cold starts; content similarity can use movie attributes immediately but may over-specialize. Afterglow combines both signals with a history-dependent weight, asks new viewers for 3–5 favorites, and explains recommendations through similar films they liked. The project emphasizes reproducible evaluation and transparent tradeoffs rather than assuming a hybrid always improves accuracy.

## Demo and features

![Afterglow homepage with movie cards, explanations and star ratings](reports/website/homepage.png)

![Bengali movie recommendations with explanations and a cinema selector](reports/website/bengali.png)

<!-- GIF placeholder: replace the image above with docs/assets/demo.gif after recording onboarding and a rating update. -->
<!-- Live demo placeholder: add the deployed Render app URL here. -->

- Searchable onboarding with 3–5 favorites and optional genres.
- Bollywood (Hindi) and Bengali browsing, with 24 verified films in each starter selection.
- Personalized recommendations, “Because you watched…” rows, and genre picks.
- Five-star feedback refreshes the profile; watched movies are excluded.
- Content-only recommendations for new users and unrated catalog movies.
- Explanations, responsive poster rows, loading states, and friendly errors.
- FastAPI validation, CORS, startup model loading, and isolated SQLite sessions.
- Docker services, health checks, pytest coverage, and GitHub Actions.

## Architecture

```mermaid
flowchart LR
    ML[MovieLens CSVs] --> ETL[Validate and clean]
    TMDB[Optional TMDB API] --> Cache[Local metadata cache]
    Cache --> ETL
    ETL --> Metadata[Movie metadata]
    Regional[Verified Hindi and Bengali catalog] --> Serving[Expanded serving catalog]
    Metadata --> Serving
    ETL --> Split[Per-user chronological split]
    Metadata --> TFIDF[TF-IDF content model]
    Split --> SVD[SVD collaborative model]
    Split --> Pop[Weighted-rating baseline]
    TFIDF --> Eval[Validation tuning and test evaluation]
    SVD --> Eval
    Pop --> Eval
    Eval --> Artifact[Saved hybrid bundle]
    Artifact --> API[FastAPI: load once]
    Serving --> API
    UI[Streamlit website] -->|Search, recommend, rate| API
    API -->|Movie cards and reasons| UI
    API <--> DB[(SQLite visitor feedback)]
    DB -. No benchmark training writes .-> Guard[Evaluation stays separate]
```

## Dataset and models

The downloaded **MovieLens ml-latest-small** snapshot contains **100,836 ratings,
9,742 movies, 610 users, and 3,683 tags**. Movie metadata can be enriched with
TMDB overviews, keywords, directors, top-five cast members, and poster paths.
The recorded benchmark has **19 genre features and zero TMDB overviews**; tags
and exported full-data rating statistics are excluded from modeling features.

The website now uses an [expanded regional catalog](docs/REGIONAL_CATALOG.md).
Its additional metadata and films are separate from the original benchmark below.

| Model | Approach |
| --- | --- |
| Popularity | IMDb-style weighted average shrinks low-count movies toward the training-set mean. |
| Content | TF-IDF over available attributes; cosine similarity to the average liked-movie vector. |
| SVD | Surprise matrix factorization; sparse SciPy/scikit-learn TruncatedSVD fallback if unavailable. |
| Hybrid | Blend normalized SVD and content scores, with more collaborative weight for longer histories. |

```text
collaborative = clip((predicted_rating - 0.5) / 4.5, 0, 1)
alpha(user) = alpha_max * rating_count / (rating_count + 50)
score = alpha(user) * collaborative + (1 - alpha(user)) * content_cosine
```

New users and movies with no training ratings use `alpha = 0`. Explanations
reference the closest liked movie. Website feedback changes the content profile;
SVD factors remain fixed until retraining. Scores shown in API responses are
ranking scores, not probabilities or star ratings.

## Evaluation results

Measured on **19,774 held-out ratings** and **587 users** with positive test items.
The split keeps timestamp ties together and is approximately 60/20/20 per user:
61,120 training, 19,942 validation, and 19,774 test interactions. Eleven alpha
ceilings were tuned on validation NDCG@10; the selected ceiling was **1.0**.
Final models were fitted on train+validation with test interactions excluded.

| Model | RMSE ↓ | Precision@10 ↑ | Recall@10 ↑ | NDCG@10 ↑ | Catalog coverage ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Popularity | 1.0185 | **0.0537** | **0.0455** | **0.0680** | 0.65% |
| Content | 1.0617 | 0.0075 | 0.0100 | 0.0105 | 9.59% |
| SVD | **0.8897** | 0.0296 | 0.0258 | 0.0372 | 2.38% |
| Hybrid | 0.9703 | 0.0218 | 0.0122 | 0.0254 | **9.65%** |

**Interpretation:** SVD reduces RMSE by **12.6%** relative to popularity. The
hybrid reaches **940 unique movies versus 63** for popularity (**14.9×** coverage),
but its NDCG@10 is lower. Popularity wins ranking accuracy in this sparse-content
benchmark; the hybrid demonstrates a coverage/accuracy tradeoff and explicit
cold-start behavior. No online engagement uplift has been measured.

Ranking uses the full catalog minus fitted history, binary relevance at ≥4 stars,
and macro averages over eligible users. Content/Hybrid RMSE uses validation-only
isotonic calibration; ranking uses their original scores. This is a per-user
temporal holdout with a fixed catalog, not a global-time replay. Aggregate scores
do not establish new-user quality. The recorded collaborative backend is
**Surprise SVD**; fallback results must be evaluated separately.

[Full report](reports/evaluation/REPORT.md) · [Raw metrics](reports/evaluation/comparison.csv) ·
[Protocol and fingerprints](reports/evaluation/protocol.json) · [Alpha chart](reports/evaluation/alpha_tuning.png)

## Run locally

Use Python 3.10+ and run from the repository root. Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
# Optional: if installation fails, the project automatically uses sparse SVD.
.\.venv\Scripts\python.exe -m pip install -r requirements-surprise.txt
# On a fresh checkout; an existing workspace only needs prepare_demo.py for regional films.
.\.venv\Scripts\python.exe -m movie_recommender.pipeline --skip-tmdb
.\.venv\Scripts\python.exe -m movie_recommender.evaluate
.\.venv\Scripts\python.exe scripts/prepare_demo.py
```

Start the API:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

In a second terminal, start the website:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open **http://localhost:8501**; API docs are at **http://localhost:8000/docs**.
On macOS/Linux, use `.venv/bin/python` in place of `.\.venv\Scripts\python.exe`.
Stop each process with Ctrl+C.

To add the regional catalog to an already prepared workspace, run only
`python scripts/prepare_demo.py` in its environment, then restart both services.
The API prefers `movies_catalog.csv` and `models/website/hybrid.joblib` when
available; the original evaluation artifacts stay separate.

No API key is needed for the demo. For enrichment, copy `.env.example` to `.env`,
set `TMDB_API_KEY` or `TMDB_ACCESS_TOKEN`, run the pipeline without `--skip-tmdb`,
then retrain. Never commit `.env`. Keep new experiment outputs separate from the
recorded benchmark using `evaluate --output-dir ... --model-path ...`.

## Run with Docker

Install Docker with Compose v2 or later, then:

```bash
docker compose up --build -d
docker compose ps
```

Open **http://localhost:8501**. The first build downloads MovieLens and fits the
serving model inside the Linux image; subsequent starts load it once. It does
not copy local model binaries, visitor feedback, or secrets. Both services run
as a non-root user. Compose waits for API readiness before starting Streamlit.

If those ports are occupied, copy `.env.example` to `.env` and change `API_PORT`
and `APP_PORT` (for example, `18000` and `18501`). Also set
`API_PUBLIC_URL=http://localhost:18000`; open `http://localhost:18501`.

```bash
docker compose logs -f api app
docker compose down
```

The named `visitor-data` volume preserves local ratings across container
recreation. The Docker demo uses MovieLens plus packaged Hindi/Bengali metadata and the saved alpha
configuration, excludes test interactions, and records its actual backend and
dependency versions in `/app/models/website/demo_manifest.json` and `/app/models/runtime_versions.txt`.
It produces ranking scores; calibrated RMSE remains part of the offline evaluator.
Set `COLLABORATIVE_BACKEND=scipy` in `.env` to explicitly build the fallback.
The Surprise evaluation table must not be attributed to that fallback artifact.

## Free deployment

Follow the [Render deployment guide](docs/DEPLOYMENT.md) for two free web services,
HTTPS poster URLs, environment variables, health checks, and an optional
[`render.yaml`](render.yaml) Blueprint. Free services sleep and lose local session
data on restart; they suit an occasional portfolio demo. No cloud deployment has
been performed automatically.

## Tests and CI

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Tests cover blend bounds, adaptive alpha, cold starts, watched-item exclusion,
chronological isolation, model persistence, API validation/CORS, public poster
URLs, feedback isolation, Streamlit onboarding, regional catalog deduplication,
cinema filters, and session migration. Tests use small local fixtures and mocked
HTTP; no dataset download or credentials are needed.
[`tests.yml`](.github/workflows/tests.yml) runs the suite on Python 3.10 and 3.13
for pushes and pull requests. CI exercises the portable SVD backend; Surprise is
optional. Browser checks are documented in [the technical guide](docs/TECHNICAL_GUIDE.md).

The Linux Docker image was built and both services passed health checks,
dependency validation, public poster loading, rating refresh, and the desktop/
mobile browser walkthrough. The Render Blueprint passed schema validation;
cloud deployment and GitHub-hosted CI have not been run from this workspace.

## Repository map

```text
data/                  Raw, cached and processed data (generated; ignored by Git)
notebooks/             Executable EDA with charts and insights
src/movie_recommender/  Data pipeline, models, evaluation, and serving adapter
api/                   FastAPI routes and request/response validation
app/                   Streamlit screens, HTTP client and styles
models/                Saved artifacts (generated; ignored by Git)
tests/                 Unit and integration tests
scripts/               Model demos, container startup and browser checks
reports/               Measured evaluation outputs and screenshots
docs/                  Deployment, technical guide and resume/interview copy
.github/workflows/     Pytest CI
```

## Future improvements

- **Two-tower retrieval:** learn user/item embeddings using richer metadata and
  retrieve candidates with approximate nearest-neighbor search.
- **Sequential model:** model recent viewing order and changing interests with
  a session encoder or transformer; evaluate with a global chronological cutoff.
- **A/B testing:** compare ranking policies using engagement and satisfaction
  metrics, with coverage, diversity and latency guardrails.
- Enrich and re-evaluate content, add durable account storage, and separately
  measure cold-user cohorts before claiming gains for onboarding.

## Portfolio and attribution

[Three resume bullets and a 60-second interview explanation](docs/PORTFOLIO.md).

MovieLens is provided by [GroupLens Research](https://grouplens.org/datasets/movielens/latest/).
Retain its [dataset terms and citation](https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html).
Optional metadata comes from [TMDB](https://developer.themoviedb.org/docs/getting-started).
The default container uses no TMDB assets. If publishing an enriched version,
include the approved logo and attribution specified in
[TMDB's guidance](https://developer.themoviedb.org/docs/faq).
