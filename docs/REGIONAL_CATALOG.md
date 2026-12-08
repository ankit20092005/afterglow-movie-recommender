# Bollywood and Bengali catalog

The website includes a starter selection of **24 Hindi/Bollywood and 24 Bengali
films**, alongside the original MovieLens library. Use **Explore cinema** on
onboarding or the homepage to choose **All movies**, **Bollywood (Hindi)**, or
**Bengali**. The selection filters search and every recommendation row, and is
saved with the visitor's preferences. English aliases and selected Bengali-script
titles are searchable.

Examples include Dangal, 3 Idiots, Lagaan, Kahaani, Piku, Andhadhun, Pather
Panchali, Charulata, Sonar Kella, Baishe Srabon, Belaseshe, and Praktan.

## Data and provenance

The packaged [seed catalog](../src/movie_recommender/resources/indian_movies.json)
contains factual titles, release years, principal cast, directors, language,
aliases, source URLs, and verification dates. Facts were checked against each
film's linked Wikipedia page on 8 December 2026. Genre labels are editorial
classifications using the existing MovieLens vocabulary. No Wikipedia plot
text or poster images are copied. Cast contains up to five principal credited
performers; it is not a verified billing order. Years may reflect a festival
premiere rather than a later theatrical release.

The list is a curated starting point, not an exhaustive film database. Bengali
currently covers Indian Bengali cinema. Untagged MovieLens films remain in
**All movies**; they are not automatically classified as Hollywood.

## Build or update

After preparing the original MovieLens files, run:

```powershell
.\.venv\Scripts\python.exe scripts/prepare_demo.py
```

This writes `data/processed/movies_catalog.csv` and
`models/website/hybrid.joblib`. Restart the API and Streamlit to load the new
catalog. Docker performs the same build automatically, without API credentials.

The merger reuses MovieLens IDs by IMDb ID or an unambiguous title/alias and year
match. This also handles international release titles and legacy IMDb IDs.
Existing ratings stay attached to their original IDs. New entries get stable
IDs starting at 10,000,001, zero rating counts, and unknown rating means.
No artificial user interactions or popularity votes are generated.

New films use the content branch of the hybrid model. For a selected regional
cinema, the serving vocabulary includes all known catalog metadata, so directors
and actors on unrated films can contribute without inventing interactions. For regional
genre rows, personalized content/hybrid scores are also used, so unrated films
can appear without being described as popular. Changing ratings still updates
the content profile and excludes watched movies.

## Benchmark separation

`movies_metadata.csv`, `models/hybrid.joblib`, and `reports/evaluation/` retain
the original MovieLens experiment. The website catalog has additional films and
content attributes; the original accuracy/coverage table does **not** measure
this expanded version. A new evaluation is needed before claiming regional
ranking quality. The website artifact still excludes the held-out rating
interactions, but its extra content comes from current metadata.

To extend the list, add a verified record with a new, unused `seed_id`, aliases,
and source URL; retain existing IDs, rebuild, and run `python -m pytest -q`.
TMDB credentials remain optional for richer metadata and real posters.
