"""Checks on splitting songs into sections: the questions, the hand labels, scoring and building."""

import json
import re

import pandas as pd
import pytest

from stan.jobs import MODELS
from stan.paths import ROOT
from stan.sections import build, label, sheets, splits
from stan.sections.questions import answer_form, describe
from stan.sections.score import compare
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


@pytest.fixture(autouse=True)
def folders(tmp_path, monkeypatch):
    monkeypatch.setattr(splits, "LABELS", tmp_path / "labels" / "sections.csv")
    monkeypatch.setattr(sheets, "TEXTS", tmp_path / "texts")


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


def test_hand_labels_are_saved_replaced_and_read_back():
    one, two = make_sheet("test/one"), make_sheet("test/two")
    splits.save_label(two, [section(1)])
    splits.save_label(one, [section(1)])
    splits.save_label(one, [section(1), section(4, "hook", ["Eminem", "Proof"])])
    assert splits.load_labels({"test/one": one, "test/two": two}) == {
        "test/one": [section(1), section(4, "hook", ["Eminem", "Proof"])],
        "test/two": [section(1)],
    }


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


def corrected(sheet, lines):
    """The same song with other lines."""
    numbered = [sheet["lines"][0] | {"line": n, "text": text} for n, text in enumerate(lines, 1)]
    return sheet | {"text_id": "corrected", "lines": numbered}


def test_work_on_a_song_survives_a_small_fix_but_not_a_rewrite():
    letters = "abcdefghijklmnopqrstuvwxyz"
    sheet = make_sheet(stanzas=[letters])
    splits.save_label(sheet, [section(1), section(10, "hook"), section(20, performers=["Proof"])])
    fixed = corrected(sheet, ["new", *letters])
    assert splits.load_labels({"test/song": fixed})["test/song"] == [
        section(1),
        section(11, "hook"),
        section(21, performers=["Proof"]),
    ]
    rewritten = corrected(sheet, letters[:20] + "123456")
    assert splits.load_labels({"test/song": rewritten}) == {}


def test_a_label_can_name_someone_the_credits_no_longer_list():
    splits.save_label(make_sheet(), [section(1, performers=["Proof", "Eminem"])])
    sheet = make_sheet(performers=["Eminem", "Bizarre"])
    label = splits.load_labels({"test/song": sheet})["test/song"]
    assert label == [section(1, performers=["Eminem", "Proof"])]


def test_trial_songs_start_with_repeated_stanzas_as_hooks(monkeypatch):
    monkeypatch.setattr(label, "TRIAL", {"D12": ["test/song", "test/solo"]})
    songs = {"test/song": make_sheet(), "test/solo": make_sheet("test/solo", ["Eminem"])}
    several, solo = label.trial_songs(songs)
    types = [(1, "verse"), (4, "hook"), (6, "verse"), (9, "hook")]
    assert several["sections"] == [section(n, type, []) for n, type in types]
    assert solo["sections"] == [section(n, type) for n, type in types]


def test_the_notebook_asks_the_models_we_rank():
    cells = json.loads((ROOT / "notebooks" / "run_models.ipynb").read_text())["cells"]
    code = "".join(line for cell in cells for line in cell["source"])
    assert re.findall(r'^    "(.+)": \[$', code, re.M) == [*MODELS, BEST, SMALL]


def test_songs_to_check_start_with_the_least_certain(monkeypatch):
    ids = ["agree", "unsure", "differ", "nobody answered", "solo"]
    songs = {id: make_sheet(id, ["Eminem"] if id == "solo" else ["Eminem", "Proof"]) for id in ids}
    first = {id: [section(1)] for id in ids[:3]} | {"unsure": [section(1, sure=False)]}
    second = {id: [section(1)] for id in ids[:2]} | {"differ": [section(1, performers=["Proof"])]}
    answers = {"Qwen3.8 27B": second, "Gemma 4 31B": first}
    monkeypatch.setattr(label, "load_model_splits", lambda sheets: answers)
    splits.save_label(songs["agree"], [section(1)])
    listed = label.songs_to_check(songs)
    assert [s["song_id"] for s in listed] == ["nobody answered", "differ", "unsure", "agree"]
    assert [s["saved"] for s in listed] == [False, False, False, True]
    assert listed[1]["other"] == {"model": "Qwen3.8 27B", "sections": second["differ"]}


def test_checking_stops_when_enough_lines_are_right(monkeypatch):
    """Someone corrects songs with planted mistakes until no more are listed."""
    right, wrong = [section(1), section(51, performers=["Proof"])], [section(1)]
    ids = [f"song {n}" for n in range(60)]
    songs = {id: make_sheet(id, stanzas=["x" * 50] * 2) for id in ids}
    # In the first ten songs one model is wrong. In another both are, and nothing gives it away.
    first = dict.fromkeys(ids, right) | dict.fromkeys([*ids[:10:2], ids[40]], wrong)
    second = dict.fromkeys(ids, right) | dict.fromkeys([*ids[1:10:2], ids[40]], wrong)
    answers = {"Gemma 4 31B": first, "Qwen3.8 27B": second}
    monkeypatch.setattr(label, "load_model_splits", lambda sheets: answers)
    known = ids[1::5]
    for id in known:
        splits.save_label(songs[id], right)

    checked = []
    while todo := [s["song_id"] for s in label.songs_to_check(songs) if not s["saved"]]:
        assert todo[0] not in checked
        checked.append(todo[0])
        splits.save_label(songs[todo[0]], right)
    assert 0 < len(checked) < 8
    assert set(checked) < set(ids[:10])
    still_wrong = [id for id in ids if first[id] == wrong and id not in checked + known]
    assert 50 * len(still_wrong) <= 0.02 * 100 * len(ids)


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
    songs = {id: make_sheet(id) for id in ids}
    songs["both"]["lines"][9]["named"] = ["Proof"]
    answers = {
        "Qwen3.8 27B": {id: [section(1, "intro")] for id in ids[:3]},
        "Gemma 4 31B": {id: [section(1), section(4, "hook")] for id in ids[:2]},
    }
    monkeypatch.setattr(build, "load_model_splits", lambda sheets: answers)
    monkeypatch.setattr(build, "PROCESSED", tmp_path)
    lines = pd.DataFrame([{"song_id": id, **line} for id in ids for line in songs[id]["lines"]])
    lines.assign(end=lines["start"] + 0.5).to_parquet(tmp_path / "lines.parquet")
    splits.save_label(songs["by hand"], [section(1, "bridge")])

    table = build.build_sections(songs)
    columns = ["song_id", "section", "type", "first_line", "last_line", "start", "end", "source"]
    assert table[columns].values.tolist() == [
        ["by hand", 1, "bridge", 1, 10, 1.0, 10.5, "hand"],
        ["both", 1, "verse", 1, 3, 1.0, 3.5, "Gemma 4 31B"],
        ["both", 2, "hook", 4, 9, 4.0, 9.5, "Gemma 4 31B"],
        ["both", 3, "hook", 10, 10, 10.0, 10.5, "Gemma 4 31B"],
        ["second only", 1, "intro", 1, 10, 1.0, 10.5, "Qwen3.8 27B"],
    ]
    # A heading says who performs the last line of "both".
    assert table["performers"].map(list).tolist()[3] == ["Proof"]
