"""Songs for the tests, all made up."""

import pandas as pd

USUAL = {"'Cause": "because", "Runnin'": "running", "a**": "ass", "99": "ninety nine"}


def make_corpus(texts, facts=None):
    """Tables like the ones in data/processed, from the lines of each song."""
    songs = pd.DataFrame(
        {
            "song_id": id,
            "title": f"Song {id}",
            "artist": "Eminem",
            "guests": [],
            "performers": ["Eminem"],
            "album": "Album",
            "track": 1,
            "year": 2000,
            "tier": 1,
            "is_skit": False,
            "seconds": 200,
            "producers": [],
            "links": [],
            "recording_id": "123",
        }
        | (facts or {}).get(id, {})
        for id in texts
    )
    lines = pd.DataFrame(
        {
            "song_id": id,
            "line": n,
            "stanza": 1,
            "start": 10.0 * n,
            "repeated": text in texts[id][: n - 1],
            "text": text,
        }
        for id in texts
        for n, text in enumerate(texts[id], 1)
    )
    words = pd.DataFrame(
        {
            "song_id": line.song_id,
            "line": line.line,
            "word": n,
            "text": word,
            "spelling": USUAL.get(word, word.lower()),
            "guessed": False,
            "ad_lib": False,
        }
        for line in lines.itertuples()
        for n, word in enumerate(line.text.split(), 1)
    )
    return songs.astype({"track": "Int64", "seconds": "Int64"}), lines, words
