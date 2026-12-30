"""What the search needs to find songs by what they are about.

Every song has a plain sentence for each passage, and one or two for the whole song. The page turns
a query into a vector with a small model, compares it with the vectors of those sentences, and can
show the closest one as the reason. The sentences are our own words, so the page may have them. It
may not have the vectors of the lyrics, because those can be turned back into lyrics.
"""

import base64

import numpy as np

from stan.meaning.describe import long_runs
from stan.meaning.songs import closest, song_vectors
from stan.vectors import SMALL, load_vectors

BROWSER_MODEL = "Xenova/GIST-small-Embedding-v0"  # the same model, made to run in a browser


def build_meaning(index, passages, model=SMALL):
    """The sentences with their songs and vectors, and the five most similar songs of each song."""
    number = {song["doc_id"]: n for n, song in enumerate(index["docs"])}
    passages = passages.dropna(subset="about")
    vectors = load_vectors(model, passages["about"])
    ids = passages["song_id"].drop_duplicates()
    close = song_vectors(ids, passages)
    similar = closest(close @ close.T)
    songs = ids.map(number).to_numpy()
    return {
        "songs": passages["song_id"].map(number).tolist(),
        "lines": [[int(lines[0]), int(lines[-1])] for lines in passages["lines"]],
        "sentences": passages["about"].tolist(),
        # Whole numbers from -127 to 127 take a quarter of the space.
        "vectors": np.round(127 * vectors / np.abs(vectors).max()).astype("int8"),
        "similar": dict(zip(songs.tolist(), songs[similar].tolist(), strict=True)),
    }


def check_meaning(meaning, index, lines):
    """Stop if a sentence repeats a long run of words from the lyrics."""
    lyrics = lines.groupby("song_id")["text"].agg("\n".join)
    for song, sentence in zip(meaning["songs"], meaning["sentences"], strict=True):
        id = index["docs"][song]["doc_id"]
        if not long_runs(sentence).isdisjoint(long_runs(lyrics[id])):
            raise ValueError(f"A sentence about {id} quotes its lyrics")


def pack(meaning):
    """The same, ready for a JSON file."""
    vectors = base64.b64encode(meaning["vectors"].tobytes()).decode()
    return {"model": BROWSER_MODEL, **meaning, "vectors": vectors}
