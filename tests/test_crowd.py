"""Checks on what the plays say about the songs, with made-up albums."""

import numpy as np
import pandas as pd
import pytest
from made_up import make_corpus

from stan import page
from stan.crowd import build, facts, picture, score

SINGLE = "album0 2"  # of the first album
LOVED = "album1 9"  # nobody released it, but people play it


@pytest.fixture
def made(monkeypatch):
    """Four albums of ten songs. The last one of each is played a quarter as often as the first."""
    texts = {f"album{a} {n}": ["la la", "la"] for a in range(4) for n in range(10)}
    about = {
        id: {"album": id.split()[0], "track": int(id[-1]) + 1, "disc": 1, "release_date": id[5]}
        for id in texts
    }
    songs, lines, _ = make_corpus(texts, about)
    plays = [
        4000 * 10 ** int(id[5]) * 2 ** (-2 * int(id[-1]) / 9 + 2 * (id in (SINGLE, LOVED)))
        for id in texts
    ]
    listeners = np.array(plays) / 5
    replays = np.where(songs["song_id"] == "album2 5", 20, 5)
    table = {
        "song_id": songs["song_id"],
        "plays": plays,
        "listeners": listeners,
        "replays": replays,
    }
    monkeypatch.setattr(build, "PLAYS", pd.DataFrame(table))
    listed = pd.DataFrame(
        {
            "key": ["songalbum02", "songalbum19", "songalbum05", "songalbum02"],
            "page": build.SINGLES,
            "heading": ["As lead artist", "Other charted and certified songs", None, "Other"],
            "Peak chart positions US": ["3", "—", "71", "9"],
            "Certifications": ["RIAA: 2× Platinum; BPI: Gold", "RIAA: Gold", np.nan, np.nan],
        }
    )
    monkeypatch.setattr(build, "load_listed", lambda client: listed)
    crowd = build.build_crowd(songs)
    return songs, lines, crowd


def test_wikipedia_says_which_songs_were_singles_and_how_they_sold(made):
    crowd = made[2].set_index("song_id")
    assert crowd.index[crowd["single"]].tolist() == [SINGLE]
    assert crowd.loc[SINGLE, ["us_peak", "us_award"]].tolist() == [3, 2]
    assert crowd.loc[LOVED, "us_award"] == 0.5
    assert np.isnan(crowd.loc[LOVED, "us_peak"])
    assert np.isnan(crowd.loc["album0 5", "us_award"])


def test_a_pick_allows_for_the_album_and_the_place_on_it(made):
    crowd = made[2].set_index("song_id")
    assert crowd.loc["album2 0", "place"] == 0 and crowd.loc["album2 9", "place"] == 1
    # With so few songs, one that stands out moves the line a little.
    assert crowd["pick"].nlargest(2).index.tolist() == [SINGLE, LOVED]
    assert crowd.loc[SINGLE, "pick"] == pytest.approx(2, abs=0.3)
    assert crowd["pick"].drop([SINGLE, LOVED]).abs().max() < 0.4
    assert crowd["repeat"].idxmax() == "album2 5"


def test_songs_off_the_studio_albums_have_no_place(made, monkeypatch):
    songs = made[0].assign(tier=[3, *[1] * 39])
    crowd = build.build_crowd(songs).set_index("song_id")
    assert crowd.loc["album0 0", ["place", "pick"]].isna().all()
    assert crowd["pick"].count() == 39


def test_the_crowd_picks_as_many_singles_as_there_were(made):
    songs, _, crowd = made
    chosen = facts.pick_singles(crowd, songs).set_index("song_id")["crowd_single"]
    assert chosen[chosen].index.tolist() == [SINGLE]
    swapped = crowd.assign(single=crowd["song_id"].isin(["album1 0", "album1 1"]))
    chosen = facts.pick_singles(swapped, songs).set_index("song_id")["crowd_single"]
    assert LOVED in chosen[chosen].index and chosen.sum() == 2
    assert facts.never_singles(crowd, songs)["title"].tolist() == [f"Song {LOVED}"]


def test_only_what_beats_luck_makes_a_song_last():
    rng = np.random.default_rng(3)
    ids = [f"album{a} {n}" for a in range(6) for n in range(20)]
    songs, *_ = make_corpus(
        {id: ["la"] for id in ids}, {id: {"album": id.split()[0]} for id in ids}
    )
    features = pd.DataFrame(rng.random((120, 30)), ids).add_prefix("noise ")
    features["sad"] = rng.random(120) > 0.7
    pick = rng.normal(0, 1, 120) + 1.5 * features["sad"]
    table = {"song_id": ids, "place": 0.5, "single": False, "pick": pick.to_numpy()}
    found = facts.what_lasts(features.astype(float), pd.DataFrame(table), songs)
    assert found.index[found["beats_luck"]].tolist() == ["sad"]
    assert found.loc["sad", "times_played"] == pytest.approx(2**1.5, rel=0.3)
    assert found.loc["sad", "songs"] == features["sad"].sum()


@pytest.mark.filterwarnings("ignore:An input array is constant")  # there are only two awards
def test_the_checks_and_the_picture_name_the_right_songs(made, monkeypatch, tmp_path):
    songs, _, crowd = made
    monkeypatch.setattr(score, "RECORD", LOVED)
    place, hits, _ = score.score_crowd(crowd, songs).values()
    assert (place, hits) == ("1", "1 of 1")

    monkeypatch.setattr(facts, "ENOUGH", 0)
    singles, replays = picture.collect(crowd, songs)
    marks = {dot["title"]: dot["marks"] for dot in singles["dots"]}
    assert marks[f"Song {SINGLE}"] == "ring lit"
    assert marks[f"Song {LOVED}"] == ""
    assert singles["y"]["names"] == ["album0", "album1", "album2", "album3"]
    assert "kept 1 of the 1" in singles["about"]
    assert "Its award in the US stands for 2 million" in str(singles["dots"])
    assert "played it 20.0 times each" in str(replays["dots"])
    monkeypatch.setattr(page, "EXPORT", tmp_path)
    monkeypatch.setattr(page, "ROOT", tmp_path)
    picture.draw_crowd(crowd, songs)
    assert "__DATA__" not in (tmp_path / "crowd.html").read_text()
