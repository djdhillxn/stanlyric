"""Checks on the rules that decide which songs are in the corpus and how they are dated."""

import re
import tomllib
from types import SimpleNamespace

import pandas as pd
import pytest

from stan.corpus import songs
from stan.corpus.__main__ import EVENTS
from stan.sources.musicbrainz import EMINEM, recording_details
from stan.sources.wikipedia import song_tables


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


def test_writers_on_wikipedia_get_the_names_we_use():
    cells = [
        "Marshall Mathers (lyrics); Luis Resto (music); ",
        "Mathers; Trevor Lawrence, Jr.; Curtis Jackson; Tony Jackson; ",
        "Lawrence; Jackson; Resto; Marshall Mathers; Mathers; ",
        "Lawrence; ",
    ]
    pages = ["One", "One", "One", "Two"]
    listed = pd.DataFrame({"key": list("abcd"), "page": pages, "Writer(s)": cells})
    writers = songs._listed_people(listed, "Writer(s)").map(songs._usual_names)
    assert writers.to_dict() == {
        "a": ["Eminem", "Luis Resto"],
        "b": ["Eminem", "Trevor Lawrence, Jr.", "50 Cent", "Tony Jackson"],
        "c": ["Trevor Lawrence, Jr.", "50 Cent", "Luis Resto", "Eminem"],
        "d": ["Lawrence"],  # nothing on this page says who that is
    }


def test_a_recording_has_codes_and_the_links_that_still_work():
    def link(type, url, ended=False):
        return {"target-type": "url", "type": type, "url": {"resource": url}, "ended": ended}

    relations = [
        link("free streaming", "https://open.spotify.com/track/1"),
        link("streaming", "https://tidal.com/track/2"),
        link("streaming", "https://music.apple.com/song/3", ended=True),
        link("purchase for download", "https://example.com/4"),
    ]
    recording = {"isrcs": ["USIR10001280"], "relations": relations}
    details = recording_details(SimpleNamespace(get=lambda *args, **kwargs: recording), "id")
    assert details["isrcs"] == ["USIR10001280"]
    assert details["links"] == ["https://open.spotify.com/track/1", "https://tidal.com/track/2"]
    assert details["writers"] == []


def test_every_event_has_a_date_a_kind_and_a_source():
    events = tomllib.loads(EVENTS.read_text())["events"]
    dates = [event["date"] for event in events]
    assert dates == sorted(dates)
    assert len({event["what"] for event in events}) == len(events)
    kinds = {"family", "loss", "health", "court", "feud", "politics", "career", "film"}
    for event in events:
        assert event.keys() == {"date", "kind", "what", "source"}
        assert re.fullmatch(r"\d{4}(-\d\d(-\d\d)?)?", event["date"])
        assert pd.notna(pd.to_datetime(event["date"]))
        assert event["kind"] in kinds
        assert event["source"].startswith("https://")


def test_a_table_keeps_the_heading_it_is_under():
    row = "<tr><td>{}</td><td>1<sup>[2]</sup></td></tr>"
    table = "<table><tr><th>{}</th><th>Year</th></tr>" + row + "</table>"
    markup = (
        "<p>Before any heading</p>"
        + '<h2 id="one">As lead artist</h2>'
        + table.format("Title", "One")
        + "<h2>Notes</h2><p>No tables</p>"
        + "<h2>Other</h2>"
        + table.format("Name", "Nobody")
        + table.format("Title", "Two")
    )
    client = SimpleNamespace(get=lambda *args, **options: {"parse": {"text": markup}})
    found = song_tables(client, "page")
    assert found[["Title", "Year", "heading"]].to_numpy().tolist() == [
        ["One", 1, "As lead artist"],
        ["Two", 1, "Other"],
    ]
