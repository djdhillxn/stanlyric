"""The songs, their lyrics, and the events of his life."""

import pandas as pd

from stan.paths import PROCESSED


def load_corpus():
    """The songs and their lines, without the skits."""
    songs, lines = (pd.read_parquet(PROCESSED / f"{name}.parquet") for name in ("songs", "lines"))
    songs = songs[~songs["is_skit"]]
    return songs, lines[lines["song_id"].isin(songs["song_id"])]
