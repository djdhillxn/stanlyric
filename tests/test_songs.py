"""Checks on the rules that decide which songs are in the corpus and how they are dated."""

import pandas as pd
import pytest

from stan.corpus import songs
from stan.sources.musicbrainz import EMINEM


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("Stan (feat. Dido)", "Stan"),
        ("Airplanes, Pt. II", "Airplanes, Part 2"),
        ("Speedom (WWC2)", "Speedom (Worldwide Choppers 2)"),
        ("’97 Bonnie & Clyde", "'97 Bonnie and Clyde"),
        ("[untitled]", "Untitled"),
    ],
)
def test_same_song_has_one_key(one, other):
    assert songs.song_key(one) == songs.song_key(other)


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("Stepdad", "Stepdad (intro)"),
        ("Chloraseptic", "Chloraseptic (remix)"),
        ("Love the Way You Lie", "Love the Way You Lie (Part II)"),
    ],
)
def test_different_recordings_have_different_keys(one, other):
    assert songs.song_key(one) != songs.song_key(other)


@pytest.mark.parametrize(
    ("dates", "first"),
    [
        (["2003-05-06", "1998", "1998-11"], "1998-11"),
        (["1999", "1999-06-15", "2002-01-05"], "1999-06-15"),
        (["", "2009"], "2009"),
        ([""], ""),
    ],
)
def test_first_date_prefers_the_earliest_year_then_a_full_date(dates, first):
    assert songs._first_date(dates) == first


def track(title, release, date, **changes):
    row = {
        "key": songs.song_key(title),
        "title": title,
        "note": "",
        "performers": ("Eminem",),
        "lead_id": EMINEM,
        "artist_ids": {EMINEM},
        "release_id": release,
        "release_title": release,
        "release_date": date,
        "studio": True,
        "alternate": False,
        "disc": 1,
        "track": 1,
        "seconds": 200,
        "recording_id": f"{release}-{title}",
    }
    return row | changes


@pytest.fixture
def one_album(monkeypatch):
    albums = [{"title": "Album", "tier": 1, "releases": ["album"]}]
    scope = {"albums": albums, "skits": [], "include": [], "exclude": []}
    monkeypatch.setattr(songs, "SCOPE", scope)
    return pd.DataFrame({"Title": ['"Single"'], "page": ["Page"], "key": ["single"]})


def test_a_skit_does_not_hide_a_song_with_the_same_title(one_album):
    tracks = pd.DataFrame(
        [
            track("Stepdad (skit)", "album", "2020-01-17", seconds=15),
            track("Stepdad", "album", "2020-01-17", track=2),
        ]
    )
    table = songs.album_songs(tracks, one_album)
    assert table["is_skit"].tolist() == [True, False]


def test_a_single_dates_its_album_song_but_another_artists_song_does_not(one_album):
    tracks = pd.DataFrame(
        [
            track("Fall", "album", "2018-08-31"),
            track("Fall", "single", "2018-06-01"),
            track("Fall", "compilation", "2001-02-06", artist_ids={"x"}, lead_id="x"),
        ]
    )
    assert songs.album_songs(tracks, one_album)["release_date"].tolist() == ["2018-06-01"]


def test_other_songs_need_both_sources(one_album):
    tracks = pd.DataFrame(
        [track("Single", "single", "2002-10-22"), track("Fan Mash-up", "fake", "2019-07-27")]
    )
    kept, left_out = songs.other_songs(tracks, one_album)
    assert kept["title"].tolist() == ["Single"]
    assert left_out["title"].tolist() == ["Fan Mash-up"]
