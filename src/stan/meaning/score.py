"""Tests the descriptions, the vectors and the topics, before we believe what they say."""

import tomllib
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from stan.meaning.describe import read_descriptions
from stan.meaning.label import PARTS, PLACE, load_labels
from stan.meaning.songs import shared_words, song_vectors
from stan.meaning.topics import (
    METHODS,
    agreement,
    count_words,
    load_sources,
    sort_passages,
    strongest,
)
from stan.vectors import BEST, SMALL, load_vectors

SUBJECTS = tomllib.loads((Path(__file__).parent / "subjects.toml").read_text())
KEPT = 0.8  # the share of the passages that each rerun gets to see
RERUNS = 5
ENOUGH = 30  # verses labeled by hand, to compare the topics with them


def score_descriptions(songs, passages):
    """How much each model described, how often it quoted, and whether the models mean the same.

    Two sentences about one passage mean the same if, of all the sentences by the other model,
    each is closest to the other.
    """
    said = read_descriptions(songs, passages[passages["passage"] > 0])
    table = said.groupby("model", sort=False).agg(
        songs=("song_id", "nunique"), sentences=("about", "size"), quotes=("quotes", "mean")
    )
    both = said.pivot(index=["song_id", "passage"], columns="model", values="about").dropna()
    if both.shape[1] == 2:
        one, other = (load_vectors(BEST, both[model]) for model in table.index)
        same = np.arange(len(both))
        table["same meaning"] = [
            ((one @ other.T).argmax(axis=1) == same).mean(),
            ((other @ one.T).argmax(axis=1) == same).mean(),
        ]
    return table


def score_by_hand(songs, passages):
    """How much of what each model said is right, part by part, as marked by hand.

    Descriptions that have changed since then don't count.
    """
    said = read_descriptions(songs, passages[passages["passage"] > 0])
    judged = load_labels().merge(said[["model", "song_id", "about"]].drop_duplicates())
    wrong = judged["wrong"].str.split()
    right = pd.DataFrame({part: [part not in parts for parts in wrong] for part in PARTS})
    models = judged["model"].to_numpy()
    return right.groupby(models).mean().assign(verses=right.groupby(models).size())


def score_vectors(passages):
    """How well closeness tells songs with a shared subject from songs without: 0.5 is luck."""
    ids = passages["song_id"].unique()
    found = {("shared words", "lyrics"): shared_words(ids)}
    for model in (BEST, SMALL):
        for source, text in {"lyrics": "text", "sentences": "about"}.items():
            vectors = song_vectors(ids, passages, model, text)
            found[model, source] = vectors @ vectors.T
    return pd.Series({name: same_subject(close, ids) for name, close in found.items()}).unstack()


def score_topics(passages, topics):
    """The three methods side by side. `passages` are the ones with topics."""
    places = zip(passages["song_id"], *(passages["lines"].str[n] for n in (0, -1)), strict=True)
    by_hand = load_labels().drop_duplicates(PLACE).set_index(PLACE)["theme"].str.lower()
    themes = pd.factorize(np.array([by_hand.get(place) for place in places], dtype=object))[0]
    sources = load_sources(passages)
    counts, names = count_words(passages)
    rng = np.random.default_rng(0)
    parts = [np.flatnonzero(rng.random(len(passages)) < KEPT) for _ in range(RERUNS)]
    rows = {}
    for method in METHODS:
        found = passages[method].to_numpy(dtype=int)
        words = topics.loc[topics["method"] == method, "words"].str.split().tolist()
        again = [
            agreement(
                found[part], strongest(sort_passages(sources[method][part], len(words), seed))
            )
            for seed, part in enumerate(parts, 100)
        ]
        uses = pd.crosstab(passages["song_id"], found).drop(columns=-1, errors="ignore")
        uses = uses / np.maximum(np.linalg.norm(uses, axis=1, keepdims=True), 1)
        rows[method] = {
            "topics": len(words),
            "left out": (found < 0).mean(),
            "reruns agree": np.mean(again),
            "words fit together": np.mean([coherence(counts, names, ten) for ten in words]),
            "different words": len(set(sum(words, []))) / sum(map(len, words)),
            "same subject": same_subject((uses @ uses.T).to_numpy(), uses.index),
            "like by hand": agreement(themes, found) if (themes >= 0).sum() >= ENOUGH else np.nan,
        }
    return pd.DataFrame(rows).T


def same_subject(closeness, ids):
    """The chance that two songs with a shared subject are closer than two without.

    Songs without a known subject don't count.
    """
    shared = {pair for songs in SUBJECTS.values() for pair in combinations(sorted(songs), 2)}
    known = set().union(*SUBJECTS.values())
    pairs = list(combinations([row for row, id in enumerate(ids) if id in known], 2))
    truth = [tuple(sorted((ids[one], ids[other]))) in shared for one, other in pairs]
    return roc_auc_score(truth, [closeness[pair] for pair in pairs])


def coherence(counts, names, words):
    """Whether some words turn up in the same passages: NPMI, on average for each two of them.

    It is 1 if two are always together, 0 if as often as by luck, and -1 if never.
    """
    seen = (counts[:, np.searchsorted(names, words)] > 0).toarray().astype(float)
    together = seen.T @ seen / len(seen)
    alone = together.diagonal()
    with np.errstate(divide="ignore", invalid="ignore"):
        fit = np.log(together / np.outer(alone, alone)) / -np.log(together)
    fit[together == 0] = -1
    return fit[np.triu_indices(len(words), 1)].mean()
