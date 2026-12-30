"""Draws the map of his songs: a page where songs about similar things lie close together.

It is a single file that works anywhere. It has titles and our own sentences, but no lyrics.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from umap import UMAP

from stan.meaning.songs import closest, pick_songs, shared_words, song_vectors

PAGE = Path(__file__).with_name("map.html")
KNOWN = 3  # songs that a topic, mood or person must be in, to be on the menu

warnings.filterwarnings("ignore", module="umap")


def draw_map(songs, passages, topics):
    """The page as text."""
    data = json.dumps(collect(songs, passages, topics), ensure_ascii=False, separators=(",", ":"))
    return PAGE.read_text().replace("__DATA__", data.replace("</", r"<\/"))


def collect(songs, passages, topics):
    """Everything the page shows: songs with places and neighbors, and what can be lit up."""
    songs = pick_songs(songs, passages)
    ids = songs["song_id"].tolist()
    vectors = song_vectors(ids, passages)
    options = {"metric": "cosine", "random_state": 0, "n_jobs": 1, "compatibility_layout": False}
    pictures = {
        "umap": UMAP(n_neighbors=10, min_dist=0.3, **options).fit_transform(vectors),
        "pca": PCA(2, random_state=0).fit_transform(vectors),
    }
    pictures = {view: _to_percent(places) for view, places in pictures.items()}

    lights = find_lights(ids, passages[passages["passage"] > 0], topics)
    rows = zip(
        songs["title"],
        songs["about"],
        *(places.tolist() for places in pictures.values()),
        closest(vectors @ vectors.T).tolist(),
        closest(shared_words(ids)).tolist(),
        strict=True,
    )
    names = ["title", "about", *pictures, "meaning", "words"]
    return {
        "songs": [dict(zip(names, row, strict=True)) for row in rows],
        "areas": {view: name_areas(at, lights["Topic"]) for view, at in pictures.items()},
        "lights": {
            kind: {name: (100 * shares[name]).round().astype(int).tolist() for name in shares}
            for kind, shares in lights.items()
        },
    }


def find_lights(ids, passages, topics):
    """What share of each song has each topic, mood, person and kind of story."""
    names = topics[topics["method"] == "sentences"].set_index("topic")["name"]
    marks = {
        "Topic": passages["sentences"].map(names),
        "Mood": passages["mood"],
        "Person": passages["people"].explode(),
        "Story": passages["story"].where(passages["story"] != "neither"),
    }
    size = passages["song_id"].value_counts()
    lights = {}
    for kind, mark in marks.items():
        mark = mark.dropna().map(lambda name: name[:1].upper() + name[1:])
        songs = passages["song_id"].loc[mark.index].to_numpy()
        found = pd.crosstab(songs, mark.to_numpy()).div(size, axis=0).reindex(ids).fillna(0)
        lights[kind] = found.loc[:, (found > 0).sum() >= KNOWN]
    return lights


def name_areas(places, shares, most=7):
    """Where to write the names of topics: amid their songs, if those lie close together."""
    main = shares.idxmax(axis=1).where(shares.max(axis=1) > 0).to_numpy()
    around = {name: places[main == name] for name in shares if (main == name).sum() >= 4}
    middles = {name: np.median(inside, axis=0) for name, inside in around.items()}
    spread = {name: _spread(inside) for name, inside in around.items()}
    areas = []
    for name in sorted(spread, key=spread.get):
        apart = [np.abs(middles[name] - middles[area["name"]]) for area in areas]
        if spread[name] < 0.6 * _spread(places) and all(x > 25 or y > 8 for x, y in apart):
            x, y = middles[name].round(1).tolist()
            areas.append({"name": name, "x": x, "y": y})
    return areas[:most]


def _spread(places):
    """How far half of some places are from their middle."""
    return np.median(np.linalg.norm(places - np.median(places, axis=0), axis=1))


def _to_percent(places):
    """The same places on a scale from 0 to 100 both ways."""
    low, high = places.min(axis=0), places.max(axis=0)
    return (100 * (places - low) / (high - low)).round(1).astype(float)
