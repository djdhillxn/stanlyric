"""Lyric sheets: what a model or a person needs in order to split a song into sections."""

import hashlib

import pandas as pd

from stan.paths import PROCESSED

SOMEONE_ELSE = "Someone else"


def load_sheets():
    """A sheet for every song with lyrics, by song ID."""
    songs = pd.read_parquet(PROCESSED / "songs.parquet").set_index("song_id")
    lines = pd.read_parquet(PROCESSED / "lines.parquet")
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
        "lines": lines[["line", "stanza", "heading", "start", "text"]].to_dict("records"),
        # Sections point at line numbers, so they only hold for the text they were made from.
        "text_id": hashlib.sha256("\n".join(lines["text"]).encode()).hexdigest()[:8],
    }
