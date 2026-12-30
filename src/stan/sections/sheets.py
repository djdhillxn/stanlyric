"""Lyric sheets: what a model needs in order to split a song into sections."""

import hashlib

import pandas as pd

from stan.paths import PROCESSED

SOMEONE_ELSE = "Someone else"


def load_sheets():
    """A sheet for every song with lyrics, by song ID. Skits have no sections."""
    songs = pd.read_parquet(PROCESSED / "songs.parquet").set_index("song_id")
    songs = songs[~songs["is_skit"]]
    lines = pd.read_parquet(PROCESSED / "lines.parquet")
    lines = lines[lines["song_id"].isin(songs.index)]
    lines["named"] = lines["named"].map(list, na_action="ignore")
    lines = lines.astype(object).where(lines.notna(), None)
    return {
        song_id: make_sheet(song_id, songs.loc[song_id], song_lines)
        for song_id, song_lines in lines.groupby("song_id", sort=False)
    }


def make_sheet(song_id, song, lines):
    """One song's credits and numbered lines, as plain values."""
    return {
        "song_id": song_id,
        "title": song["title"],
        "artist": song["artist"],
        "album": song["album"],
        "year": int(song["year"]),
        "performers": list(song["performers"]),
        "writers": list(song["writers"]),
        "lines": lines[["line", "stanza", "heading", "named", "start", "text"]].to_dict("records"),
        # Sections point at line numbers, so this says which text the numbers belong to.
        "text_id": hashlib.sha256("\n".join(lines["text"]).encode()).hexdigest()[:8],
    }
