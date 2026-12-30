"""Measures how fast the songs are rapped, from the times of their lines."""

import numpy as np
import pandas as pd

from stan.paths import PROCESSED
from stan.sections.performers import find_performers

SPANS = [15, 30]  # seconds, for the fastest part of a song


def time_lines(songs, lines):
    """The lines that have times, with their words, their syllables and who performs them.

    Ad-libs don't count. `performer` is empty for a line by several people, or by who knows whom.
    """
    columns = ["song_id", "line", "syllables", "ad_lib"]
    words = pd.read_parquet(PROCESSED / "words.parquet", columns=columns)
    counts = words[~words["ad_lib"]].groupby(["song_id", "line"])["syllables"]
    lines = lines[lines["end"] > lines["start"]]
    lines = lines.join(counts.agg(words="size", syllables="sum"), on=["song_id", "line"])
    people = find_performers(songs, lines)
    alone = people.map(lambda names: names[0] if len(names) == 1 else None)
    return lines.assign(performer=alone).fillna({"words": 0, "syllables": 0})


def measure(lines):
    """One row for each song, and one for each person who performs lines of it alone.

    `performer` is empty for the song as a whole. `rate` is the syllables per second while someone
    raps, and `fastest_15` that of the fastest 15 seconds, which start at `at_15`.
    """
    everyone = [((song, None), part) for song, part in lines.groupby("song_id")]
    rows = []
    for (song, person), part in [*everyone, *lines.groupby(["song_id", "performer"])]:
        seconds = (part["end"] - part["start"]).sum()
        row = {"song_id": song, "performer": person, "words": part["words"].sum()}
        row |= {"seconds": seconds, "rate": part["syllables"].sum() / seconds}
        for span in SPANS:
            most, at = fastest(part, span, "syllables") if seconds >= span else (np.nan, np.nan)
            row |= {f"fastest_{span}": most / span, f"at_{span}": at}
        rows.append(row)
    return pd.DataFrame(rows)


def fastest(lines, span, unit):
    """The most words or syllables in any stretch of so many seconds, and when it starts.

    The words of a line are taken to be spread evenly, so half of a line counts for half.
    """
    start, end = lines["start"].to_numpy(), lines["end"].to_numpy()
    begin = np.concatenate([start, end - span])  # the fullest one starts or ends with a line
    inside = np.minimum(end, begin[:, None] + span) - np.maximum(start, begin[:, None])
    counts = inside.clip(0) / (end - start) @ lines[unit].to_numpy(float)
    return counts.max(), begin[counts.argmax()]
