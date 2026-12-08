"""Serving artifact provenance and the hosted PORT contract."""

import json

import pandas as pd
import pytest

from movie_recommender.evaluation import temporal_split
from movie_recommender.hybrid import HybridRecommender
from scripts.prepare_demo import prepare_demo
from scripts.serve import server_command


def test_demo_build_excludes_test_pairs_and_records_actual_backend(web_assets, tmp_path):
    metadata = pd.read_csv(web_assets["metadata_path"], keep_default_na=False)
    metadata.loc[metadata.movieId == 9, "overview"] = "regionaluniqueterm"
    metadata.to_csv(web_assets["metadata_path"], index=False)
    ratings = pd.DataFrame([(user, movie, 4.0, movie) for user in [1, 2, 3] for movie in range(1, 7)],
                           columns=["userId", "movieId", "rating", "timestamp"])
    ratings_path = tmp_path / "ratings.csv"
    ratings.to_csv(ratings_path, index=False)
    selected = tmp_path / "selected.json"
    selected.write_text(json.dumps({"alpha_max": 0.8, "history_scale": 50,
                                    "like_threshold": 4, "backend": "surprise_svd"}))
    output = tmp_path / "demo"
    result = prepare_demo(web_assets["metadata_path"], ratings_path, output, selected, backend="scipy")
    fitted = HybridRecommender.load(output / "hybrid.joblib")
    assert "regionaluniqueterm" in fitted.content_.vectorizer_.vocabulary_
    split = temporal_split(ratings)
    for uid, rows in split.test.groupby("userId"):
        assert set(rows.movieId).isdisjoint(fitted.collaborative_.seen_movies_[uid])
    assert result["train_rows"] == len(split.train) + len(split.validation)
    assert result["excluded_test_rows"] == len(split.test)
    assert result["backend"] == "scipy_truncated_svd"
    assert json.loads((output / "demo_manifest.json").read_text()) == result


@pytest.mark.parametrize("role,module", [("api", "uvicorn"), ("app", "streamlit")])
def test_service_commands_honor_hosted_port(role, module):
    command = server_command(role, 10000)
    assert command[1:3] == ["-m", module]
    assert "0.0.0.0" in command
    assert "10000" in command
    with pytest.raises(ValueError):
        server_command(role, 0)
