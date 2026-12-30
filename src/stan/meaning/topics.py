"""Sorts his passages into topics in three ways, and names the topics.

words      NMF, the classic: which words keep turning up together?
lyrics     BERTopic's recipe on the lyrics: UMAP squeezes their vectors, HDBSCAN finds the groups
sentences  the same recipe on the plain sentences about them

The recipe is written out, because the BERTopic package would bring PyTorch along.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfTransformer,
)
from sklearn.metrics import adjusted_rand_score
from umap import UMAP

from stan.paths import PROCESSED
from stan.vectors import BEST, center, load_vectors

METHODS = ["words", "lyrics", "sentences"]
LEAST = 0.01  # the share of his passages that a topic needs
RUNS = 5  # luck plays a part, so the most typical of several runs counts
WORDS = 10  # to describe a topic with
WORD = r"(?<![\w'])[a-z]{3,}(?![\w'])"  # no contractions, such as "don't"
FILLERS = "gonna wanna gotta tryna gimme lemme kinda outta yeah".split()

# UMAP explains at every start what its options do.
warnings.filterwarnings("ignore", module="umap")


def find_topics(passages):
    """How strongly each passage belongs to each topic: a table of weights for each method."""
    sources = load_sources(passages)
    found = {}
    for method in reversed(METHODS):  # NMF gets as many topics as the sentences have
        count = found["sentences"].shape[1] if found else None
        runs = [sort_passages(sources[method], count, seed) for seed in range(RUNS)]
        agree = [sum(agreement(strongest(a), strongest(b)) for b in runs) for a in runs]
        found[method] = runs[int(np.argmax(agree))]
    return found


def load_sources(passages):
    """What each method goes by: the words of the passages, or one of two kinds of vectors."""
    return {
        "words": TfidfTransformer(sublinear_tf=True).fit_transform(count_words(passages)[0]),
        "lyrics": center(load_vectors(BEST, passages["text"])),
        "sentences": center(load_vectors(BEST, passages["about"])),
    }


def sort_passages(source, count, seed):
    """One run of a method. The topic with the most passages comes first."""
    if isinstance(source, np.ndarray):
        options = {"metric": "precomputed", "random_state": seed, "n_jobs": 1}
        squeeze = UMAP(n_components=5, min_dist=0, compatibility_layout=False, **options)
        places = squeeze.fit_transform(np.clip(1 - source @ source.T, 0, None))
        # "leaf" takes the smallest groups. By default, most passages often end up in a single one.
        options = {"min_cluster_size": max(round(LEAST * len(source)), 5), "min_samples": 5}
        group = HDBSCAN(cluster_selection_method="leaf", **options).fit_predict(places)
        # A row with a 1 for its group. Those without a group (-1) get the last column, left out.
        weights = np.eye(group.max() + 2)[group][:, :-1]
    else:
        model = NMF(count, init="nndsvdar", random_state=seed, max_iter=500)
        weights = model.fit_transform(source) * model.components_.sum(axis=1)
    topic = strongest(weights)
    size = np.bincount(topic[topic >= 0], minlength=weights.shape[1])
    return weights[:, np.argsort(-size, kind="stable")]


def strongest(weights):
    """The number of each passage's topic, or -1 if it belongs to none."""
    return np.where(weights.any(axis=1), weights.argmax(axis=1), -1)


def agreement(one, other):
    """How well two runs agree on the passages that both sort: 1 is perfect, 0 is luck."""
    both = (one >= 0) & (other >= 0)
    return adjusted_rand_score(one[both], other[both])


def count_words(passages):
    """How often each passage has each word, and the words. Very common ones are left out."""
    words = pd.read_parquet(PROCESSED / "words.parquet", columns=["song_id", "line", "spelling"])
    by_line = words.groupby(["song_id", "line"])["spelling"].agg(" ".join).rename("words")
    lines = passages[["song_id", "lines"]].explode("lines").join(by_line, on=["song_id", "lines"])
    texts = lines["words"].fillna("").groupby(level=0, sort=False).agg(" ".join)
    skip = [*ENGLISH_STOP_WORDS, *FILLERS]
    counter = CountVectorizer(token_pattern=WORD, stop_words=skip, min_df=5, max_df=0.1)
    return counter.fit_transform(texts), counter.get_feature_names_out()


def describe_topics(passages, found):
    """A name, the typical words and the size of each topic of each method.

    The name is the most typical of the themes that the models gave its passages.
    """
    counter = CountVectorizer(analyzer=lambda theme: [theme])
    themes = counter.fit_transform(passages["theme"]), counter.get_feature_names_out()
    words = count_words(passages)
    rows = []
    for method in METHODS:
        weights = found[method]
        names = []
        both = zip(most_typical(weights, *themes), most_typical(weights, *words), strict=True)
        for number, (named, said) in enumerate(both):
            names.append(next((name for name in named if name not in names), named[0]))
            songs = passages.loc[strongest(weights) == number, "song_id"]
            sizes = len(songs), songs.nunique()
            rows.append((method, number, names[-1], " ".join(said[:WORDS]), *sizes))
    return pd.DataFrame(rows, columns=["method", "topic", "name", "words", "passages", "songs"])


def most_typical(weights, counts, names):
    """The names in each topic, by how much they set it apart: BERTopic's c-TF-IDF."""
    by_topic = (counts.T @ weights).T
    share = by_topic / by_topic.sum(axis=1, keepdims=True)
    uses = np.maximum(by_topic.sum(axis=0), 1e-9)
    rarity = np.log(1 + by_topic.sum() / len(by_topic) / uses)
    typical = share * rarity
    order = np.argsort(-typical, axis=1, kind="stable")
    return [names[row[score[row] > 0]] for row, score in zip(order, typical, strict=True)]
