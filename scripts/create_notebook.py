"""Rebuild the editable EDA notebook. The notebook itself is checked in."""

from pathlib import Path
from textwrap import dedent

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
cells = []


def markdown(text):
    cells.append(nbf.v4.new_markdown_cell(dedent(text).strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(dedent(text).strip()))


markdown("""
# MovieLens: exploratory data analysis

Understand the feedback and catalog before choosing a recommendation model.
Run all cells with the project's virtual environment. This notebook uses all four
MovieLens tables and needs **no TMDB key**. All numeric insights update on rerun.

Source: [GroupLens ml-latest-small](https://grouplens.org/datasets/movielens/latest/).
The snapshot is intended for education and development; it is not a picture of current viewing habits.
""")
code("""
from pathlib import Path
import sys

# Also works when Jupyter starts in notebooks/ instead of the project root.
ROOT = next(path for path in [Path.cwd(), *Path.cwd().parents]
            if (path / 'src' / 'movie_recommender').is_dir())
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import Markdown, display
from movie_recommender.data import download_movielens, load_movielens
from movie_recommender.preprocess import clean_ratings

sns.set_theme(style='whitegrid', palette='deep')
plt.rcParams.update({'figure.figsize': (9, 4.5), 'figure.dpi': 120})
FIGURES = ROOT / 'notebooks' / 'figures'
FIGURES.mkdir(exist_ok=True)

def show_chart(name):
    plt.tight_layout()
    plt.savefig(FIGURES / f'{name}.png', dpi=140, bbox_inches='tight')
    plt.show()

data = load_movielens(download_movielens(ROOT / 'data' / 'raw'))
ratings = clean_ratings(data.ratings)
movies, links, tags = data.movies, data.links, data.tags
display(pd.DataFrame({'table': ['ratings', 'movies', 'links', 'tags'],
                      'rows': [len(ratings), len(movies), len(links), len(tags)]}))
ratings.head()
""")
markdown("""
## 1. Rating distribution
Count each half-star rating explicitly; a continuous histogram would hide the discrete scale.
""")
code("""
counts = ratings['rating'].value_counts().reindex(np.arange(0.5, 5.1, 0.5), fill_value=0).sort_index()
fig, ax = plt.subplots()
ax.bar(counts.index, counts.values, width=0.38, color='#4169a1')
ax.set(xlabel='Rating (stars)', ylabel='Number of ratings', title='How do users rate movies?', xticks=counts.index)
show_chart('01_rating_distribution')
display(Markdown(f"**Insight:** The mean is **{ratings['rating'].mean():.2f}/5** and "
                 f"**{ratings['rating'].ge(4).mean():.1%}** of ratings are at least 4 stars. "
                 "Observed ratings reflect movies users chose to watch; missing ratings are not dislikes."))
""")
markdown("""
**Modeling implication:** Compare against a mean-rating baseline before claiming improvement from matrix factorization.
""")
markdown("""
## 2. Ratings per user: activity and the long tail
The ranked curve and log-scaled histogram show activity differences without letting a few very active users dominate the axes.
""")
code("""
per_user = ratings.groupby('userId').size().sort_values(ascending=False)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(np.arange(1, len(per_user) + 1), per_user.values, color='#4169a1')
axes[0].set(xscale='log', yscale='log', xlabel='User rank (most active first)', ylabel='Ratings', title='User activity by rank')
axes[1].hist(per_user, bins=np.geomspace(per_user.min(), per_user.max() + 1, 28), color='#38a08d')
axes[1].set(xscale='log', xlabel='Ratings per user', ylabel='Users', title='Distribution of user activity')
show_chart('02_ratings_per_user')
top_users = max(1, int(np.ceil(len(per_user) * 0.1)))
display(Markdown(f"**Insight:** The median user has **{per_user.median():.0f}** ratings, "
                 f"while the most active user has **{per_user.max():,}**. The top 10% of users supply "
                 f"**{per_user.iloc[:top_users].sum() / per_user.sum():.1%}** of ratings. "
                 "Evaluate by user as well as by rating so heavy users do not hide weak results for others."))
""")
markdown("""
**Sampling caveat:** GroupLens selected users with at least 20 ratings. This sample does not directly test true new-user performance.
""")
markdown("""
## 3. Ratings per movie: popularity and the long tail
Include all catalog movies when counting; show zero-rating items separately because logarithmic axes cannot display zero.
""")
code("""
per_movie = ratings.groupby('movieId').size().reindex(movies['movieId'], fill_value=0).sort_values(ascending=False)
positive = per_movie[per_movie > 0]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].plot(np.arange(1, len(positive) + 1), positive.values, color='#4169a1')
axes[0].set(xscale='log', yscale='log', xlabel='Movie rank (most rated first)', ylabel='Ratings', title='Movie popularity by rank')
axes[1].hist(positive, bins=np.geomspace(1, positive.max() + 1, 28), color='#e39c45')
axes[1].set(xscale='log', xlabel='Ratings per movie (positive only)', ylabel='Movies', title='Popularity distribution')
show_chart('03_ratings_per_movie')
display(Markdown(f"**Insight:** **{per_movie.le(5).mean():.1%}** of catalog movies have at most five ratings, "
                 f"and **{per_movie.eq(0).sum():,}** have none. The median is **{per_movie.median():.0f}**. "
                 "Content features can help represent these poorly rated items; track catalog coverage as well as accuracy."))
""")
markdown("""
**Modeling implication:** Keep unpopular and unrated titles in the metadata table. Dropping them would remove an important reason to build a hybrid recommender.
""")
markdown("""
## 4. User–movie sparsity
Sparsity = 1 − unique observed user–movie pairs / (users × catalog movies).
This uses the complete catalog, including unrated movies, without constructing a dense matrix.
""")
code("""
n_users, n_movies = ratings['userId'].nunique(), len(movies)
n_pairs = len(ratings[['userId', 'movieId']].drop_duplicates())
density = n_pairs / (n_users * n_movies)
sparsity = 1 - density
fig, ax = plt.subplots(figsize=(9, 3))
ax.barh(['User–movie pairs'], [density * 100], color='#4169a1', label='Observed')
ax.barh(['User–movie pairs'], [sparsity * 100], left=[density * 100], color='#d9e2ec', label='Unobserved')
ax.set(xlim=(0, 100), xlabel='Percent of possible pairs', title=f'Catalog sparsity: {sparsity:.2%}')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.28), ncol=2)
show_chart('04_sparsity')
active_movies = ratings['movieId'].nunique()
active_sparsity = 1 - n_pairs / (n_users * active_movies)
display(Markdown(f"**Insight:** Only **{density:.2%}** of the **{n_users * n_movies:,}** possible pairs are observed "
                 f"(catalog sparsity **{sparsity:.2%}**; rated-items-only sparsity **{active_sparsity:.2%}**). "
                 "Use sparse matrices; missing feedback means unknown preference, not a zero-star rating."))
""")
markdown("""
**Modeling implication:** Surprise optimizes observed ratings. The fallback SVD factorizes centered residuals with zero at unobserved positions, so it is an approximation and needs separate evaluation.
""")
markdown("""
## 5. Top genres
Explode the multi-label genre field: a movie can contribute to several genre counts.
""")
code("""
genre_series = movies['genres'].str.split('|').explode()
genre_counts = genre_series[genre_series.ne('(no genres listed)')].value_counts()
fig, ax = plt.subplots(figsize=(9, 6))
genre_counts.head(15).sort_values().plot.barh(ax=ax, color='#38a08d')
ax.set(xlabel='Movies with genre', ylabel='', title='Top 15 genres in the catalog')
show_chart('05_top_genres')
display(Markdown(f"**Insight:** **{genre_counts.index[0]}** is the largest genre with **{genre_counts.iloc[0]:,}** movies "
                 f"(**{genre_counts.iloc[0] / len(movies):.1%}** of the catalog). Counts overlap because movies have multiple genres. "
                 "Broad genres alone will produce coarse similarities; combine them with plot, cast and keywords."))
""")
markdown("""
**Interpretation:** Genre frequency measures catalog composition, not how much users like that genre.
""")
markdown("""
## 6. Movies per release year
Extract a four-digit year only from a trailing `(YYYY)` in the MovieLens title.
Keep unknown years missing; do not label them as year zero.
""")
code("""
years = movies['title'].str.extract(r'\\((\\d{4})\\)\\s*$', expand=False).astype('Int64')
year_counts = years.dropna().value_counts().sort_index()
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.bar(year_counts.index.astype(int), year_counts.values, width=0.9, color='#8563ad')
ax.set(xlabel='Release year', ylabel='Movies in catalog', title='Which release years are represented?')
show_chart('06_movies_per_year')
display(Markdown(f"**Insight:** The most represented year is **{year_counts.idxmax()}** "
                 f"with **{year_counts.max():,}** movies; **{years.isna().sum()}** titles have no parseable year. "
                 "This is the release-year mix of this sample, not annual movie production or current popularity."))
""")
markdown("""
**Evaluation implication:** Use the rating timestamp for chronological train/validation/test splits. A release year alone does not say when a user expressed a preference.

## Next: modeling without leakage

- Use `movies_metadata.csv` for movie content and `ratings_clean.csv` for user–movie feedback.
- Split feedback first. Recompute popularity statistics from training ratings only; the exported count and mean summarize the full dataset for EDA.
- User tags also have timestamps. Filter tags at the training cutoff and rebuild content features for a temporal benchmark.
- Fit text transforms on the training catalog appropriate to the evaluation setting. Current TMDB descriptions are not historical snapshots.
- Compare popularity, content-only and collaborative baselines before blending their scores. Measure RMSE for rating prediction and Recall@K/NDCG@K/coverage for ranking, and exclude already-seen movies.
""")

notebook = nbf.v4.new_notebook(cells=cells)
notebook.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10"},
}
target = ROOT / "notebooks" / "01_movielens_eda.ipynb"
target.parent.mkdir(exist_ok=True)
nbf.write(notebook, target)
print(f"Wrote {target}")
