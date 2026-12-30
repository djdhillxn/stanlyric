"""Checks on how fast he raps and on what beat, with made-up songs."""

import numpy as np
import pandas as pd
import pytest
from made_up import make_corpus

from stan.sections import performers
from stan.speed import facts, picture, rate, score, tempo


def make_lines(starts, ends, syllables, song="a", performer="Eminem"):
    table = {"start": starts, "end": ends, "syllables": syllables, "words": syllables}
    lines = pd.DataFrame(table).assign(song_id=song, performer=performer)
    return lines.assign(line=range(1, len(lines) + 1))


@pytest.mark.parametrize(
    ("seconds", "most", "at"),
    [
        (2, 20, 10),  # all of the fast line and nothing else
        (4, 22, 8),  # with half of the line before it
        (1, 10, 10),  # half of the fast line
        (99, 28, 0),  # the whole song
    ],
)
def test_the_fastest_part_can_start_and_end_inside_a_line(seconds, most, at):
    lines = make_lines([0, 6, 10], [4, 10, 12], [4, 4, 20])
    assert rate.fastest(lines, seconds, "syllables") == (pytest.approx(most), at)


def test_everyone_who_raps_lines_alone_gets_a_row(tmp_path, monkeypatch):
    for module in (rate, performers):
        monkeypatch.setattr(module, "PROCESSED", tmp_path)
    facts_about = {"both": {"performers": ["Eminem", "Proof"]}}
    songs, lines, words = make_corpus({"alone": ["la la"] * 4, "both": ["la la"] * 6}, facts_about)
    lines["end"] = lines["start"] + 10
    lines.loc[lines.index[-1], "end"] = np.nan  # nobody knows when it ends
    words = words.assign(syllables=5)
    words.loc[0, "ad_lib"] = True
    words.to_parquet(tmp_path / "words.parquet")
    timed = rate.time_lines(songs, lines)
    assert timed["syllables"].tolist() == [5, *[10] * 8]
    table = rate.measure(timed).fillna({"performer": "everyone"})
    # Without the sections, we don't know who raps what in a song by two people.
    assert table[["song_id", "performer"]].to_numpy().tolist() == [
        ["alone", "everyone"],
        ["both", "everyone"],
        ["alone", "Eminem"],
    ]
    assert table["rate"].tolist() == [35 / 40, 1, 35 / 40]

    sections = {"song_id": "both", "first_line": [1, 3, 4], "last_line": [2, 3, 6]}
    people = [["Eminem"], ["Eminem", "Proof"], ["Proof"]]
    pd.DataFrame(sections | {"performers": people}).to_parquet(tmp_path / "sections.parquet")
    table = rate.measure(rate.time_lines(songs, lines)).set_index(["song_id", "performer"])
    assert table.loc[("both", "Eminem"), "seconds"] == 20
    assert table.loc[("both", "Proof"), "seconds"] == 20
    assert table.loc[("both", "Proof"), "fastest_15"] == 1
    assert np.isnan(table.loc[("both", "Proof"), "fastest_30"])  # there is too little of it


@pytest.mark.parametrize("beats", [72, 96.5, 118])
def test_the_lines_give_the_tempo_away(beats):
    rng = np.random.default_rng(2)
    bar = 4 * 60 / beats
    starts = 7 + bar * np.sort(rng.choice(90, 60, replace=False)) + rng.normal(0, 0.04, 60)
    lines = make_lines(starts, starts + 1, [4] * 60)
    words = pd.DataFrame({"song_id": [], "start": []})
    found = tempo.find_tempos(lines, words).loc["a"]
    assert found["ours"] == pytest.approx(beats, abs=0.2)
    assert found["clear"] > tempo.CLEAR
    anywhere = make_lines(np.sort(rng.uniform(0, 240, 60)), 0, 4)
    assert tempo.find_tempos(anywhere, words).loc["a", "clear"] < tempo.CLEAR


def test_a_tempo_needs_a_second_opinion_unless_it_is_clear():
    found = {
        "same": (90, 1, 90.5),
        "double": (90, 1, 180),
        "different": (90, 9, 100),
        "alone and clear": (90, 1.5, None),
        "alone": (90, 1.1, None),
    }
    tempos = pd.DataFrame(found, index=["ours", "clear", "theirs"]).T.astype(float)
    speed = tempo.add_tempo(pd.DataFrame({"song_id": [*found], "rate": 3}), tempos)
    trusted = speed.set_index("song_id")["per_beat"].dropna()
    assert trusted.to_dict() == {"same": 2, "double": 2, "alone and clear": 2}


def test_the_checks_compare_with_what_others_measured(monkeypatch):
    record = {"song": "a", "seconds": 2, "unit": "syllables", "count": 25}
    monkeypatch.setattr(score, "RECORDS", [record])
    songs, *_ = make_corpus({"a": ["la"]})
    table = score.score_records(songs, make_lines([0, 6, 10], [4, 10, 12], [4, 4, 20]))
    assert table["difference"].tolist() == [pytest.approx(-0.2)]
    ours = np.linspace(60, 120, 50)
    tempos = pd.DataFrame({"ours": ours, "theirs": np.where(ours < 90, ours * 2, ours + 9)})
    found = score.score_tempos(tempos)
    assert found["the same"] == 0.5
    assert found["by luck"] < 0.2


def test_the_facts_are_only_about_him():
    songs, *_ = make_corpus({id: ["la"] for id in "abcdef"})
    songs["release_date"] = "2000-05-23"
    # The fast line comes last, and a guest is always slower.
    his = [make_lines([0, 20, 40], [20, 40, 60], [40, 40, 90], song) for song in songs["song_id"]]
    guests = [make_lines([60], [90], [30], song, "Proof") for song in songs["song_id"]]
    lines = pd.concat([*his, *guests], ignore_index=True)
    tempos = tempo.find_tempos(lines, pd.DataFrame({"song_id": [], "start": []}))
    speed = tempo.add_tempo(rate.measure(lines), tempos)
    fastest = facts.fastest_songs(speed, songs, 1)
    assert fastest.iloc[0].tolist() == ["Song a", 4.5, "0:40", 3.7, 170]
    by_album = facts.speed_by_album(speed, songs)
    assert by_album.to_numpy().tolist() == [["Album", 6, 2.8, 4.5, "Song a"]]
    ahead = facts.compare_speeds(speed, songs).loc["than his guests on the same song"]
    assert ahead["faster by"] == pytest.approx(170 / 60 - 1)
    alone = lines[lines["performer"] == "Eminem"]
    thirds = facts.find_fastest_part(speed, songs, alone)
    assert thirds["songs"].to_dict() == {"first": 0, "second": 0, "last": 6}

    passages = pd.DataFrame(
        {"song_id": song, "mood": mood, "lines": numbers}
        for song in songs["song_id"]
        for mood, numbers in {"sad": [1, 2], "angry": [3]}.items()
    )
    moods = facts.by_mood(lines, passages)
    assert moods["faster by"].round(2).to_dict() == {"angry": 1.25, "sad": -0.56}
    # Next to a part without any words, nothing can be said about how much faster he is.
    lines.loc[(lines["song_id"] == "a") & (lines["line"] < 3), "syllables"] = 0
    assert facts.by_mood(lines, passages)["songs"].to_dict() == {"angry": 5, "sad": 6}
    shown = picture.collect(speed, songs)
    assert [dot["y"] for dot in shown[1]["dots"]] == [4.5] * 6


def test_speeds_are_compared_between_the_right_songs():
    years = {"early": 2000, "gap": 2011, "late": 2018, "guest": 2018}
    texts = {f"{name} {n}": ["la"] for name in years for n in range(8)}
    about = {id: {"year": years[id.split()[0]], "tier": 3 if "guest" in id else 1} for id in texts}
    songs, *_ = make_corpus(texts, about)
    pace = {"early": 4, "gap": 99, "late": 6, "guest": 7}
    speed = pd.DataFrame({"song_id": [*texts], "performer": "Eminem", "fastest_15": 9.0})
    speed["rate"] = [pace[id.split()[0]] + int(id[-1]) / 100 for id in texts]
    table = facts.compare_speeds(speed, songs)
    assert table["songs"].tolist() == [16, 8]
    assert table["faster by"].tolist() == [pytest.approx(2), pytest.approx(1)]
    assert (table["at least"] > 0.9).all()
