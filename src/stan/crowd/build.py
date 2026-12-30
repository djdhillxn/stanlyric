"""Builds the table of how popular each song is: plays, singles, chart peaks and sales awards."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

from stan.beliefs import album_songs
from stan.corpus.songs import load_listed, song_key
from stan.sources import wikipedia

# From ListenBrainz on 2026-12-30, where people log what they listen to. A song has many recordings,
# such as the one on the single and the one on the album. `plays` adds them all up. `listeners` and
# `replays`, the plays per listener, are those of the biggest one, because the same people play
# several.
PLAYS = pd.read_csv(Path(__file__).with_name("plays.csv"))
SINGLES = "Eminem singles discography"  # the page on Wikipedia
RELEASED = ["As lead artist", "As featured artist", "Promotional singles"]  # its headings
AWARD = re.compile(r"RIAA: ?(?:(\d+)× ?)?(Diamond|Platinum|Gold)")
MILLIONS = {"Gold": 0.5, "Platinum": 1, "Diamond": 10}
LEAST = 100  # plays, or a song says too little


def build_crowd(songs):
    """One row per song that people play.

    single    whether it was released as one
    us_peak   its best place in the US chart
    us_award  the millions of copies that its US award stands for
    place     where it is on its album, from 0 for the first song to 1 for the last
    pick      how far its plays beat what is usual for that place: 1 is twice as many, -1 is half
    repeat    how far its `replays` beat those of songs with about as many listeners

    Only the songs on his 12 studio albums have a place and a pick.
    """
    keys = songs[["song_id"]].assign(key=songs["title"].map(song_key))
    crowd = PLAYS[PLAYS["plays"] >= LEAST].merge(keys, on="song_id")
    crowd = crowd.merge(load_singles(), how="left", on="key")
    crowd["single"] = crowd["single"].eq(True)
    crowd = crowd.merge(_find_places(songs), how="left", on="song_id")
    crowd["pick"] = _pick(crowd)
    listeners, replays = np.log2(crowd["listeners"]), np.log2(crowd["replays"])
    crowd["repeat"] = replays - np.polyval(np.polyfit(listeners, replays, 1), listeners)
    return crowd.drop(columns=["key", "album"])


def load_singles():
    """What Wikipedia says about each of his songs that was a single, charted or got an award."""
    listed = load_listed(wikipedia.make_client())
    listed = listed[listed["page"] == SINGLES]
    awards = listed["Certifications"].astype(str).str.extract(AWARD)
    singles = pd.DataFrame(
        {
            "key": listed["key"],
            "single": listed["heading"].isin(RELEASED),
            "us_peak": pd.to_numeric(listed["Peak chart positions US"], errors="coerce"),
            "us_award": awards[0].astype(float).fillna(1) * awards[1].map(MILLIONS),
        }
    )
    return singles.sort_values("single", ascending=False).drop_duplicates("key")


def _find_places(songs):
    albums = album_songs(songs).sort_values(["album", "disc", "track"])
    order = albums.groupby("album").cumcount()
    return albums[["song_id", "album"]].assign(
        place=order / order.groupby(albums["album"]).transform("max")
    )


def _pick(crowd):
    """How many doublings each song is above what is usual for its place on its album.

    The first songs of an album are played most. Singles are too, so they get a level of their own
    here, or an album with an early single would make its place look better than it is.
    """
    on_album = crowd.dropna(subset="place")
    plays = np.log2(on_album["plays"])
    plays -= plays.groupby(on_album["album"]).transform("median")
    known = np.c_[np.ones(len(on_album)), on_album["place"], on_album["single"]]
    level, slope, _ = np.linalg.lstsq(known, plays, rcond=None)[0]
    return plays - level - slope * on_album["place"]
