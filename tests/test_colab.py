"""Checks on the trip to Google Colab and back, and on how the results are written down."""

import numpy as np
import pandas as pd
import pytest

from stan import colab, results


@pytest.fixture
def drive(tmp_path, monkeypatch):
    """A computer with a Google Drive app and an empty project."""
    monkeypatch.setattr(colab.Path, "home", lambda: tmp_path)
    monkeypatch.setattr(colab, "ANSWERS", tmp_path / "answers")
    monkeypatch.setattr(colab, "PROCESSED", tmp_path / "processed")
    drive = tmp_path / "Library" / "CloudStorage" / "GoogleDrive-me@example.com" / "My Drive"
    drive.mkdir(parents=True)
    return drive


def put_results(folder):
    (folder / "tables").mkdir(parents=True)
    for name in ("A model.jsonl", "vectors.npz", "stan.zip", "tables/topics.parquet"):
        (folder / name).write_text(name)


def test_the_answers_and_tables_come_home_and_the_rest_stays(drive, tmp_path):
    put_results(drive / "stan")
    colab.get()
    came = {str(path.relative_to(tmp_path)) for path in tmp_path.glob("[ap]*/*")}
    assert came == {"answers/A model.jsonl", "answers/vectors.npz", "processed/topics.parquet"}


def test_a_downloaded_folder_does_as_well(drive, tmp_path):
    put_results(tmp_path / "Downloads" / "stan")
    colab.get(tmp_path / "Downloads" / "stan")
    assert (tmp_path / "answers" / "vectors.npz").exists()


def test_nothing_comes_home_before_colab_is_done(drive, tmp_path):
    (drive / "stan").mkdir()
    (drive / "stan" / "A model.jsonl").write_text("{}")
    with pytest.raises(SystemExit, match="isn't done yet"):
        colab.get()
    assert not (tmp_path / "answers").exists()


def test_a_drive_that_cannot_be_read_says_what_to_do(tmp_path, monkeypatch):
    monkeypatch.setattr(colab.Path, "home", lambda: tmp_path)
    with pytest.raises(SystemExit, match="python -m stan get ~/Downloads/stan"):
        colab.get()


def test_the_drive_with_a_stan_folder_wins(drive):
    other = drive.parents[1] / "GoogleDrive-another@example.com" / "My Drive"
    other.mkdir(parents=True)
    assert colab.find_folder() == other / "stan"  # neither has one, so the first one gets it
    (drive / "stan").mkdir()
    assert colab.find_folder() == drive / "stan"


def test_a_column_has_as_many_decimals_as_it_needs():
    table = pd.DataFrame(
        {
            "whole": [1200.0, 3.0],
            "one": [1.0, 2.5],
            "two": [1.0, 2 / 3],
            "share": [0.256, np.nan],
            "fine": [True, False],
            "name": ["a", None],
            "count": [7, 8],
        }
    )
    shown = results._table("Title", table)
    assert shown["columns"] == [*table]
    assert shown["rows"] == [
        ["1,200", "1.0", "1.00", "26%", "yes", "a", "7"],
        ["3", "2.5", "0.67", "", "no", "", "8"],
    ]


def test_rows_can_have_names():
    table = pd.DataFrame({"songs": [3]}, index=["A model"])
    shown = results._table("Title", table, index=True)
    assert (shown["columns"], shown["rows"]) == (["", "songs"], [["A model", "3"]])
