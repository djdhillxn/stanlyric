"""Cuts every song into passages of about eight lines, short enough to be about one thing.

A passage ends where a stanza does if it can. Lines that repeat an earlier one are left out, so a
hook counts once.
"""

import pandas as pd

from stan.paths import PROCESSED

SIZE = 8  # lines
HIM = "Eminem"


def load_passages():
    """The passages of every song with lyrics, and whether each one is his.

    In songs with guests, that takes the table of sections. Until there is one, only the songs that
    he performs alone count as his.
    """
    songs = pd.read_parquet(PROCESSED / "songs.parquet")
    lines = pd.read_parquet(PROCESSED / "lines.parquet")
    alone = {song.song_id for song in songs.itertuples() if list(song.performers) == [HIM]}
    his = {}
    path = PROCESSED / "sections.parquet"
    for section in pd.read_parquet(path).itertuples() if path.exists() else ():
        for line in range(section.first_line, section.last_line + 1):
            his[section.song_id, line] = HIM in section.performers

    passages = cut_passages(lines[~lines["song_id"].isin(songs.loc[songs["is_skit"], "song_id"])])
    passages["his"] = [
        song_id in alone or 2 * sum(his.get((song_id, n), False) for n in numbers) > len(numbers)
        for song_id, numbers in zip(passages["song_id"], passages["lines"], strict=True)
    ]
    return passages


def load_lyrics():
    """The full lyrics of every song, with the lines that repeat."""
    lines = pd.read_parquet(PROCESSED / "lines.parquet", columns=["song_id", "text"])
    return lines.groupby("song_id")["text"].agg("\n".join)


def cut_passages(lines):
    """One row per passage of each song, with the numbers of its lines and their text."""
    rows = []
    for song_id, new in lines[~lines["repeated"]].groupby("song_id", sort=False):
        start = 0
        for passage, end in enumerate(_find_ends(new["stanza"].tolist()), 1):
            part = new.iloc[start:end]
            rows.append((song_id, passage, part["line"].tolist(), "\n".join(part["text"])))
            start = end
    return pd.DataFrame(rows, columns=["song_id", "passage", "lines", "text"])


def _find_ends(stanzas):
    """Where to cut a song, given the stanza of each line: the cheapest of all possible ways.

    A passage costs more the further it is from `SIZE` lines, for every further stanza it takes in,
    and if it ends inside a stanza.
    """
    best = [(0, [])]  # for the first n lines: what they cost, and where their passages end
    for end in range(1, len(stanzas) + 1):
        inside = end < len(stanzas) and stanzas[end] == stanzas[end - 1]
        options = []
        for start in range(max(end - 2 * SIZE, 0), end):
            cost, ends = best[start]
            further = stanzas[end - 1] - stanzas[start]
            cost += ((end - start) / SIZE - 1) ** 2 + 0.2 * further + 0.6 * inside
            options.append((cost, [*ends, end]))
        best.append(min(options))
    return best[-1][1]
