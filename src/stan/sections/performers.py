"""Says who performs each line, for everything that is about one person's words."""

import pandas as pd

from stan.paths import PROCESSED

HIM = "Eminem"


def find_performers(songs, lines):
    """The people who perform each line, or an empty tuple where we don't know.

    In songs with several people, that takes the table of sections. Until there is one, only songs
    that a single person performs are known.
    """
    people = {song.song_id: tuple(song.performers) for song in songs.itertuples()}
    known = {}
    path = PROCESSED / "sections.parquet"
    for section in pd.read_parquet(path).itertuples() if path.exists() else ():
        for line in range(section.first_line, section.last_line + 1):
            known[section.song_id, line] = tuple(section.performers)
    found = [
        people[song] if len(people[song]) == 1 else known.get((song, line), ())
        for song, line in zip(lines["song_id"], lines["line"], strict=True)
    ]
    return pd.Series(found, lines.index, dtype=object)
