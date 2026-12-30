"""How close songs are to each other: by what they are about, and by the words they share."""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from stan.paths import PROCESSED
from stan.sections.performers import HIM
from stan.vectors import BEST, center, load_vectors, unit

SHORTEST = 200  # words. Shorter songs say too little to compare them


def pick_songs(songs, passages):
    """His own songs that say enough, by title, with a sentence on what each one is about."""
    said = passages.dropna(subset="about")
    about = said[said["passage"] == 0].set_index("song_id")["about"]
    length = passages["text"].str.split().str.len().groupby(passages["song_id"]).sum()
    enough = songs["song_id"].map(length) >= SHORTEST
    songs = songs[(songs["artist"] == HIM) & enough & songs["song_id"].isin(said["song_id"])]
    songs = songs.assign(about=songs["song_id"].map(about).fillna(""))
    return songs.sort_values("title", key=lambda titles: titles.str.lower().str.strip("['"))


def song_vectors(ids, passages, model=BEST, text="about"):
    """The average vector of each song's sentences, or of its lyrics.

    The product of two says how close the songs are.
    """
    passages = passages[passages["song_id"].isin(ids)].dropna(subset=text)
    vectors = pd.DataFrame(center(load_vectors(model, passages[text])))
    return unit(vectors.groupby(passages["song_id"].to_numpy()).mean().loc[ids].to_numpy())


def shared_words(ids):
    """How close each two songs are by the words they share. Rare words count for more."""
    words = pd.read_parquet(PROCESSED / "words.parquet", columns=["song_id", "spelling"])
    texts = words.groupby("song_id")["spelling"].agg(list).loc[ids]
    counter = TfidfVectorizer(analyzer=lambda text: text, sublinear_tf=True, min_df=2, max_df=0.5)
    weights = counter.fit_transform(texts)
    return (weights @ weights.T).toarray()


def closest(closeness, count=5):
    """The numbers of the songs that are closest to each song, closest first."""
    others = closeness.copy()
    np.fill_diagonal(others, -np.inf)
    return np.argsort(-others, axis=1, kind="stable")[:, :count]
