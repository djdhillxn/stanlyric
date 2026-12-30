"""Checks on splitting songs into sections: the questions, the answers, and the table."""

import json
import re

import pandas as pd
import pytest

from stan import jobs
from stan.jobs import MODELS
from stan.paths import ROOT
from stan.sections import build, sheets, splits
from stan.sections.questions import answer_form, ask, describe
from stan.vectors import BEST, SMALL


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
            {
                "line": i,
                "stanza": n,
                "heading": None,
                "named": None,
                "start": float(i),
                "text": letter,
            }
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


def test_a_question_shows_credits_line_numbers_stanzas_and_headings():
    sheet = make_sheet(performers=["Eminem", "Mr. Porter"], stanzas=["ab", "c"])
    sheet["lines"][2]["heading"] = "[Hook]"
    assert describe(sheet) == (
        "Song: Song, by D12 (2001)\nFrom: Album\nPerformers:\n- Eminem\n"
        "- Mr. Porter (also Denaun, Denaun Porter, Kon Artis, Porter)\n"
        "\n1. a\n2. b\n\n[Hook]\n3. c"
    )


def test_a_question_does_not_give_away_the_names_in_headings():
    sheet = make_sheet(stanzas=["ab"])
    sheet["lines"][0] |= {"heading": "[Verse 1: Proof]", "named": ["Proof"]}
    assert describe(sheet).endswith("- Eminem\n- Proof\n\n1. a\n2. b")


def test_an_answer_can_only_name_the_performers_or_someone_else():
    form = answer_form(make_sheet())["properties"]["sections"]["items"]["properties"]
    assert form["performers"]["items"]["enum"] == ["Eminem", "Proof", "Someone else"]


def test_an_untidy_answer_is_put_in_order():
    answer = [
        section(6, "hook", ["Proof", "Eminem", "Proof"]),
        section(4, sure=False),
        section(2, "intro"),
        section(2),
        section(11, "outro"),  # past the end
    ]
    assert splits.tidy(answer, make_sheet()) == [
        section(1, sure=False),
        section(6, "hook", ["Eminem", "Proof"]),
    ]


def test_an_answer_can_name_someone_the_credits_no_longer_list():
    sheet = make_sheet(performers=["Eminem", "Bizarre"])
    answer = [section(1, performers=["Proof", "Eminem"])]
    assert splits.tidy(answer, sheet) == [section(1, performers=["Eminem", "Proof"])]


def test_skits_have_no_sheet(tmp_path, monkeypatch):
    monkeypatch.setattr(sheets, "PROCESSED", tmp_path)
    credits = {"title": "Song", "artist": "D12", "album": None, "year": 2001}
    credits |= {"performers": ["Eminem"], "writers": []}
    songs = [{"song_id": id, "is_skit": id == "skit", **credits} for id in ("song", "skit")]
    pd.DataFrame(songs).to_parquet(tmp_path / "songs.parquet")
    lines = pd.DataFrame([{"song_id": id, **make_sheet()["lines"][0]} for id in ("song", "skit")])
    lines["named"] = [["Eminem"], None]
    lines.to_parquet(tmp_path / "lines.parquet")
    (sheet,) = sheets.load_sheets().values()
    assert sheet["song_id"] == "song"
    assert sheet["lines"][0]["named"] == ["Eminem"]
    assert sheet["lines"][0]["heading"] is None


def test_the_notebook_asks_the_models_we_rank():
    cells = json.loads((ROOT / "notebooks" / "run_models.ipynb").read_text())["cells"]
    code = "".join(line for cell in cells for line in cell["source"])
    assert re.findall(r'^    "(.+)": \[$', code, re.M) == [*MODELS, BEST, SMALL]


@pytest.fixture
def answered(tmp_path, monkeypatch):
    """Three songs that both models split, one that only the second did, and one that none did."""
    ids = ["alone", "both", "printed", "second only", "none"]
    songs = {id: make_sheet(id) for id in ids} | {"alone": make_sheet("alone", ["Eminem"])}
    songs["printed"]["lines"][9]["named"] = ["Proof"]
    first = {id: [section(1), section(4, "hook")] for id in ids[:3]}
    second = {id: [section(1, "intro", ["Proof", "Eminem"])] for id in ids[:4]}
    rows = [
        {name: ask(songs[id])[name] for name in ("id", "text_id", "key")}
        | {"job": "sections", "model": model, "answer": {"sections": split}, "time": 0}
        for model, by_song in zip(MODELS, (first, second), strict=True)
        for id, split in by_song.items()
    ]
    monkeypatch.setattr(jobs, "ANSWERS", tmp_path)
    (tmp_path / "answers.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    monkeypatch.setattr(build, "PROCESSED", tmp_path)
    lines = pd.DataFrame([{"song_id": id, **line} for id in ids for line in songs[id]["lines"]])
    lines.assign(end=lines["start"] + 0.5).to_parquet(tmp_path / "lines.parquet")
    return songs, splits.load_splits(songs)


def test_the_table_prefers_printed_names_then_the_most_trusted_model(answered):
    table = build.build_sections(*answered)
    first, second = MODELS
    columns = ["song_id", "section", "type", "first_line", "last_line", "start", "end", "source"]
    assert table.loc[table["song_id"] != "alone", columns].values.tolist() == [
        ["both", 1, "verse", 1, 3, 1.0, 3.5, first],
        ["both", 2, "hook", 4, 10, 4.0, 10.5, first],
        ["printed", 1, "verse", 1, 3, 1.0, 3.5, first],
        ["printed", 2, "hook", 4, 9, 4.0, 9.5, first],
        ["printed", 3, "hook", 10, 10, 10.0, 10.5, first],
        ["second only", 1, "intro", 1, 10, 1.0, 10.5, second],
    ]
    # A heading says who performs the last line of "printed".
    assert table.set_index("song_id").loc["printed", "performers"].map(list).tolist()[2] == [
        "Proof"
    ]


def test_the_scores_hold_the_models_against_printed_names_and_each_other(answered):
    table = build.score_sections(*answered)
    first, second = MODELS
    assert table.index.tolist() == [
        f"{first} against printed names",
        f"{second} against printed names",
        f"{first} against {second}",
    ]
    # Only the last line of one song has a name, and the first model gave it to someone else.
    assert table.iloc[0].tolist() == [1, 1, 0, 0]
    assert table.iloc[1].tolist() == [1, 1, 0, 0]
    # Two songs with several performers. The names differ, but Eminem is always one of them.
    assert table.iloc[2].tolist() == [2, 20, 0, 1]
