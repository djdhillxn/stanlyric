"""Collects what the web of quotes shows: an arc from every song to the older ones it points to."""

from pathlib import Path

import pandas as pd

from stan.page import draw
from stan.quotes.facts import find_meant
from stan.quotes.score import KNOWN

PAGE = Path(__file__).with_name("arcs.html")


def draw_quotes(links, songs, lines):
    """Save the picture as data/export/quotes.html."""
    draw(PAGE, collect(links, songs, lines), "quotes")


def collect(links, songs, lines):
    """The songs in order of release, and the links between them that he means.

    Each link has a sentence on what he does with the older song, and where to hear it. There are no
    lyrics. The known callbacks that our search misses are in it too.
    """
    sentences = {(known["newer"], known["older"]): known["why"] for known in KNOWN}
    starts = lines.set_index(["song_id", "line"])["start"]
    found = {}
    for link in find_meant(links).query("kind != 'album'").itertuples():
        pair = link.newer, link.older
        at = [
            _find_start(starts, link.newer, link.newer_lines),
            _find_start(starts, link.older, link.older_lines),
        ]
        found.setdefault(pair, {"why": sentences.get(pair, link.why), "at": at})
    for pair, why in sentences.items():
        found.setdefault(pair, {"why": why, "at": [None, None]})

    songs = songs[songs["song_id"].isin({song for pair in found for song in pair})]
    songs = songs.sort_values(["release_date", "disc", "track"])
    number = {song: n for n, song in enumerate(songs["song_id"])}
    return {
        "songs": [{"title": song.title, "year": int(song.year)} for song in songs.itertuples()],
        "links": [
            {"newer": number[newer], "older": number[older]} | link
            for (newer, older), link in found.items()
        ],
    }


def _find_start(starts, song, numbers):
    """The second at which a passage starts, if there is one and its song has times."""
    second = starts.get((song, numbers[0])) if len(numbers) else None
    return None if pd.isna(second) else round(second)
