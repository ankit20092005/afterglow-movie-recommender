import io
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from movie_recommender.data import download_movielens, load_movielens


def test_download_load_and_reuse_without_network(tmp_path, monkeypatch, sample_data):
    archive = io.BytesIO()
    with ZipFile(archive, "w") as zipped:
        for name in ("movies", "ratings", "links", "tags"):
            zipped.writestr(f"ml-latest-small/{name}.csv", getattr(sample_data, name).to_csv(index=False))
        zipped.writestr("ml-latest-small/README.txt", "Dataset terms")
        zipped.writestr("../../outside.txt", "Should never be extracted")
    session = Mock()
    session.__enter__ = Mock(return_value=session)
    session.__exit__ = Mock(return_value=False)
    reply = Mock()
    reply.__enter__ = Mock(return_value=reply)
    reply.__exit__ = Mock(return_value=False)
    reply.iter_content.return_value = [archive.getvalue()]
    session.get.return_value = reply
    monkeypatch.setattr("movie_recommender.data.requests.Session", lambda: session)
    path = download_movielens(tmp_path)
    loaded = load_movielens(path)
    assert loaded.links.loc[0, "imdbId"] == "0114709"
    assert str(loaded.links["tmdbId"].dtype) == "Int64"
    assert (path / "README.txt").exists()
    assert (path / "download_manifest.json").exists()
    assert not (tmp_path.parent / "outside.txt").exists()
    assert download_movielens(tmp_path) == path
    assert session.get.call_count == 1


def test_loader_rejects_duplicate_catalog_ids(tmp_path, sample_data):
    sample_data.movies.loc[1, "movieId"] = 1
    for name in ("movies", "ratings", "links", "tags"):
        getattr(sample_data, name).to_csv(tmp_path / f"{name}.csv", index=False)
    with pytest.raises(ValueError, match="Duplicate movieId"):
        load_movielens(tmp_path)

