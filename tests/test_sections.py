"""Checks on splitting songs into sections: the questions, the hand labels, scoring and building."""

import json
import re

import pandas as pd
import pytest

from stan.paths import ROOT
from stan.sections import build, label, splits
from stan.sections.questions import answer_form, describe
from stan.sections.score import compare


def make_sheet(id="test/song", performers=("Eminem", "Proof"), stanzas=("abc", "xy", "def", "xy")):
    """A song where each letter is a line."""
    letters = [(n, letter) for n, stanza in enumerate(stanzas, 1) for letter in stanza]
    return {
        "song_id": id,
        "title": "Song",
        "artist": "D12",
        "album": "Album",
        "year": 2001,
        "performers": list(performers),
        "writers": [],
        "lines": [
            {"line": i, "stanza": n, "heading": None, "start": float(i), "text": letter}
            for i, (n, letter) in enumerate(letters, 1)
        ],
        "text_id": "12e45678",
    }


def section(first_line, type="verse", performers=("Eminem",), sure=True):
    return {
        "first_line": first_line,
        "type": type,
        "performers": list(performers),
        "sure": sure,
    }


@pytest.fixture(autouse=True)
def label_file(tmp_path, monkeypatch):
    monkeypatch.setattr(splits, "LABELS", tmp_path / "labels" / "sections.csv")


def test_a_question_shows_credits_line_numbers_stanzas_and_headings():
    sheet = make_sheet(performers=["Eminem", "Mr. Porter"], stanzas=["ab", "c"])
    sheet["lines"][2]["heading"] = "[Hook]"
    assert describe(sheet) == (
        "Song: Song, by D12 (2001)\nFrom: Album\nPerformers:\n- Eminem\n"
        "- Mr. Porter (also Denaun, Denaun Porter, Kon Artis, Porter)\n"
        "\n1. a\n2. b\n\n[Hook]\n3. c"
    )


def test_an_answer_can_only_name_the_performers_or_someone_else():
    form = answer_form(make_sheet())["properties"]["sections"]["items"]["properties"]
    assert form["performers"]["items"]["enum"] == ["Eminem", "Proof", "Someone else"]
    assert form["first_line"]["maximum"] == 10


def test_an_untidy_answer_is_put_in_order():
    answer = [
        section(6, "hook", ["Proof", "Eminem", "Proof"]),
        section(4, sure=False),
        section(2, "intro"),
        section(2),
    ]
    assert splits.tidy(answer, make_sheet()) == [
        section(1, sure=False),
        section(6, "hook", ["Eminem", "Proof"]),
    ]


def test_hand_labels_are_saved_replaced_and_read_back():
    one, two = make_sheet("test/one"), make_sheet("test/two")
    splits.save_label(two, [section(1)])
    splits.save_label(one, [section(1)])
    splits.save_label(one, [section(1), section(4, "hook", ["Eminem", "Proof"])])
    assert splits.load_labels({"test/one": one, "test/two": two}) == {
        "test/one": [section(1), section(4, "hook", ["Eminem", "Proof"])],
        "test/two": [section(1)],
    }


def test_hand_labels_are_dropped_when_the_lyrics_change():
    sheet = make_sheet()
    splits.save_label(sheet, [section(1)])
    assert splits.load_labels({"test/song": sheet | {"text_id": "00000000"}}) == {}


def test_trial_songs_start_with_repeated_stanzas_as_hooks(monkeypatch):
    monkeypatch.setattr(label, "TRIAL", {"D12": ["test/song", "test/solo"]})
    sheets = {"test/song": make_sheet(), "test/solo": make_sheet("test/solo", ["Eminem"])}
    several, solo = label.trial_songs(sheets)
    types = [(1, "verse"), (4, "hook"), (6, "verse"), (9, "hook")]
    assert several["sections"] == [section(n, type, []) for n, type in types]
    assert solo["sections"] == [section(n, type) for n, type in types]


def test_the_notebook_offers_the_models_we_rank():
    cells = json.loads((ROOT / "notebooks" / "run_models.ipynb").read_text())["cells"]
    offered = re.search(r"^model = .*# @param (.*)$", "".join(cells[1]["source"]), re.M)
    assert json.loads(offered[1]) == splits.MODELS


def test_songs_to_check_start_with_the_least_certain(monkeypatch):
    ids = ["agree", "unsure", "differ", "nobody answered", "solo"]
    sheets = {id: make_sheet(id, ["Eminem"] if id == "solo" else ["Eminem", "Proof"]) for id in ids}
    first = {id: [section(1)] for id in ids[:3]} | {"unsure": [section(1), section(9, sure=False)]}
    second = {"agree": [section(1)], "differ": [section(1), section(6, "verse", ["Proof"])]}
    answers = {"Qwen3.8 27B": second, "Gemma 4 31B": first}
    monkeypatch.setattr(label, "load_model_splits", lambda sheets: answers)
    splits.save_label(sheets["agree"], [section(1)])
    songs = label.songs_to_check(sheets)
    assert [s["song_id"] for s in songs] == ["nobody answered", "differ", "unsure", "agree"]
    assert [s["saved"] for s in songs] == [False, False, False, True]
    assert songs[1]["other"] == {"model": "Qwen3.8 27B", "sections": second["differ"]}


def test_scores_count_lines_and_nearby_starts():
    answer = [section(1), section(5, "hook", ["Proof"]), section(9, "verse", ["Proof"])]
    truth = [section(1), section(4, "hook", ["Eminem", "Proof"])]
    pairs = pd.DataFrame(compare(answer, truth, make_sheet()), columns=["measure", "agrees"])
    assert pairs.groupby("measure")["agrees"].agg(["sum", "count"]).to_dict("index") == {
        "type": {"sum": 7, "count": 10},
        "Eminem or not": {"sum": 4, "count": 10},
        "performers": {"sum": 3, "count": 10},
        "performers when sure": {"sum": 3, "count": 10},
        "section starts": {"sum": 2, "count": 3},
    }


def test_the_table_prefers_hand_labels_then_the_most_trusted_model(tmp_path, monkeypatch):
    ids = ["by hand", "both", "second only", "none"]
    sheets = {id: make_sheet(id) for id in ids}
    answers = {
        "Qwen3.8 27B": {id: [section(1, "intro")] for id in ids[:3]},
        "Gemma 4 31B": {id: [section(1), section(4, "hook")] for id in ids[:2]},
    }
    monkeypatch.setattr(build, "load_model_splits", lambda sheets: answers)
    monkeypatch.setattr(build, "PROCESSED", tmp_path)
    lines = pd.DataFrame([{"song_id": id, **line} for id in ids for line in sheets[id]["lines"]])
    lines.assign(end=lines["start"] + 0.5).to_parquet(tmp_path / "lines.parquet")
    splits.save_label(sheets["by hand"], [section(1, "bridge")])

    table = build.build_sections(sheets)
    columns = ["song_id", "section", "type", "first_line", "last_line", "start", "end", "source"]
    assert table[columns].values.tolist() == [
        ["by hand", 1, "bridge", 1, 10, 1.0, 10.5, "hand"],
        ["both", 1, "verse", 1, 3, 1.0, 3.5, "Gemma 4 31B"],
        ["both", 2, "hook", 4, 10, 4.0, 10.5, "Gemma 4 31B"],
        ["second only", 1, "intro", 1, 10, 1.0, 10.5, "Qwen3.8 27B"],
    ]
