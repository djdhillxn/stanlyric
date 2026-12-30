"""Finds pairs of his songs that are about the same thing in different words, and tests them.

The models say what the two songs share, and whether they belong together. They get some random
pairs as well, without knowing it. That shows how alike any two of his songs seem.
"""

import hashlib
import random
from itertools import combinations

import numpy as np
import pandas as pd

from stan.jobs import answers_about_songs, question, record
from stan.meaning.songs import pick_songs, shared_words, song_vectors

NEAR = 5  # each song is among this many closest to the other by meaning
FAR = 0.1  # and not among this share of the closest by shared words
RANDOM = 60  # pairs to compare with

INSTRUCTIONS = """\
You know Eminem's music inside out. You will get short descriptions of two of his songs, one \
sentence for the whole song and then one for each part. The two may have something in common that \
few people have noticed.

- shared: one sentence of 10 to 25 words that says what the two have in common. Be concrete: name \
the situation, the feeling or the person, and leave out what is true of most of his songs.
- close: true if a fan would agree that the two belong together, and false if it is a stretch.

Use plain words, call Eminem "he", and start with "Both" or "In both".

Answer with JSON only, in this form:
{"shared": "Both ...", "close": true}
"""


def find_pairs(songs, passages):
    """Pairs of his songs that are close by meaning but not by words, the closest first.

    `meaning` and `words` say how close: 1 if each is the other's closest song. The random pairs
    come last, and have neither.
    """
    ids = np.array(pick_songs(songs, passages)["song_id"])
    vectors = song_vectors(ids, passages)
    meaning, words = _places(vectors @ vectors.T), _places(shared_words(ids))
    pairs = pd.DataFrame(combinations(range(len(ids)), 2), columns=["one", "other"])
    one, other = pairs["one"], pairs["other"]
    pairs["meaning"] = np.maximum(meaning[one, other], meaning[other, one])
    pairs["words"] = np.minimum(words[one, other], words[other, one])
    pairs = pairs.assign(one=ids[one], other=ids[other])
    alike = (pairs["meaning"] <= NEAR) & (pairs["words"] > FAR * len(ids))
    found = pairs[alike].sort_values(["meaning", "words"], ascending=[True, False])
    others = random.Random(8).sample(pairs.index[~alike].tolist(), min(RANDOM, (~alike).sum()))
    return pd.concat([found, pairs.loc[others, ["one", "other"]]], ignore_index=True)


def _places(closeness):
    """The place of each song in the list of the closest songs to each song."""
    others = closeness.copy()
    np.fill_diagonal(others, np.inf)
    return np.argsort(np.argsort(-others, axis=1, kind="stable"), axis=1)


def ask_all(pairs, passages):
    """The question about each pair of songs, with everything we say about both."""
    said = passages.dropna(subset="about").groupby("song_id")["about"].agg("\n".join)
    form = record({"shared": {"type": "string"}, "close": {"type": "boolean"}})
    questions = []
    for one, other in zip(pairs["one"], pairs["other"], strict=True):
        content = f"Song A\n{said[one]}\n\nSong B\n{said[other]}"
        text_id = hashlib.sha256(content.encode()).hexdigest()[:8]
        questions.append(question(f"{one} + {other}", text_id, INSTRUCTIONS, content, form))
    return questions


def add_answers(pairs, passages, lyrics):
    """Add what the songs of each pair share, and whether all models say they belong together."""
    rows = [
        {"shared": best.get("shared"), "close": all(said["close"] for said in answers)}
        for answers, best in answers_about_songs(ask_all(pairs, passages), "shared", lyrics)
    ]
    return pairs.join(pd.DataFrame(rows)).dropna(subset="shared")


def score_pairs(pairs):
    """How many pairs belong together: those that we found, and random ones."""
    kinds = pairs["meaning"].notna().map({True: "found by meaning", False: "random"})
    return pairs.groupby(kinds)["close"].agg(pairs="size", **{"belong together": "mean"})
