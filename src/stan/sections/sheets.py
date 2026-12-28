"""Lyric sheets: what a model or a person needs in order to split a song into sections."""

import hashlib

import pandas as pd

from stan.paths import PROCESSED, ROOT

SOMEONE_ELSE = "Someone else"
TEXTS = ROOT / "data" / "texts"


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


def keep_text(sheet):
    """Save a song's lyrics, so that sections made from them can move to a corrected text."""
    TEXTS.mkdir(parents=True, exist_ok=True)
    text = "\n".join(line["text"] for line in sheet["lines"])
    (TEXTS / f"{sheet['text_id']}.txt").write_text(text)


def kept_text(text_id):
    """The lines of a text that was saved this way, or none if it wasn't."""
    path = TEXTS / f"{text_id}.txt"
    return path.read_text().split("\n") if path.exists() else []
