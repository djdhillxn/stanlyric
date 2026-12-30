"""What the plays say about his songs, for the picture and the cards."""

import numpy as np
import pandas as pd

from stan.meaning.map import find_lights
from stan.meaning.songs import song_vectors
from stan.speed.rate import measure, time_lines
from stan.vectors import BEST, load_vectors, unit

ENOUGH = 500  # listeners, to say how often they come back
ROUNDS = 1000  # of shuffling, to see what luck can do
CHANCE = 0.95  # of the rounds that something has to beat


def pick_singles(crowd, songs):
    """The songs that the crowd would have made singles: as many of each album as there really were.

    `crowd_single` marks them.
    """
    albums = crowd.dropna(subset="place").merge(
        songs[["song_id", "title", "album", "release_date"]]
    )
    by_album = albums.groupby("album")
    chosen = by_album["pick"].rank(ascending=False) <= by_album["single"].transform("sum")
    return albums.assign(crowd_single=chosen)


def never_singles(crowd, songs, count=10):
    """The songs that sold the most without being a single, in millions of copies in the US."""
    sold = crowd[crowd["place"].notna() & ~crowd["single"]].dropna(subset="us_award")
    sold = sold.merge(songs[["song_id", "title"]]).sort_values(
        ["us_award", "plays"], ascending=False
    )
    names = {"title": "song", "us_award": "million copies"}
    return sold[list(names)].rename(columns=names).head(count)


def on_repeat(crowd, songs, count=10):
    """The songs whose listeners play them most often, next to songs with as many listeners."""
    known = crowd[crowd["listeners"] >= ENOUGH].merge(songs[["song_id", "title"]])
    known = known.sort_values("repeat", ascending=False).head(count)
    return pd.DataFrame({"song": known["title"], "times as often as usual": 2 ** known["repeat"]})


def find_features(songs, lines, passages=None, topics=None):
    """What each song is like in numbers. What it is about needs the passages and their topics."""
    features = pd.DataFrame(
        {
            "repeats itself": lines.groupby("song_id")["repeated"].mean(),
            "fast": measure(time_lines(songs, lines))
            .query("performer.isna()")
            .set_index("song_id")["rate"],
        }
    )
    if passages is None:
        return features
    parts = passages[(passages["passage"] > 0) & passages["about"].notna()]
    ids = parts["song_id"].unique()
    vectors = pd.DataFrame(load_vectors(BEST, parts["about"])).groupby(parts["song_id"].to_numpy())
    vectors = unit(vectors.mean().loc[ids].to_numpy())
    features["unusual for him"] = pd.Series(-vectors @ vectors.mean(axis=0), ids)
    lights = find_lights(ids, parts, topics)
    shares = [table.add_prefix(f"{kind}: ") for kind, table in lights.items()]
    return features.join(shares)


def what_lasts(features, crowd, songs):
    """What the album songs that people play have in common, if they were never singles.

    The number of plays compares the songs that have more of something than most with the others.
    `link` is the rank correlation. With so many things to look at, some will seem to matter by
    luck. To beat luck, a link has to be stronger than the strongest one that turns up when the
    plays of each album are shuffled.
    """
    cuts = crowd[crowd["place"].notna() & ~crowd["single"]].merge(songs[["song_id", "album"]])
    cuts = cuts[cuts["song_id"].isin(features.dropna().index)].sort_values("album")
    features = features.loc[cuts["song_id"]].loc[:, lambda table: table.nunique() > 1]
    ranks, pick = _standard(features.rank().to_numpy()), _standard(cuts["pick"].rank().to_numpy())
    rng, album = np.random.default_rng(0), pd.factorize(cuts["album"])[0]
    shuffled = [pick[np.lexsort((rng.random(len(cuts)), album))] for _ in range(ROUNDS)]
    luck = np.abs(ranks.T @ np.array(shuffled).T).max(axis=0) / len(cuts)
    link = ranks.T @ pick / len(cuts)
    more = features > features.median()
    pick = cuts["pick"].to_numpy()
    return pd.DataFrame(
        {
            "songs": more.sum(),
            "times as many plays": [
                2 ** (pick[more[name]].mean() - pick[~more[name]].mean()) for name in more
            ],
            "link": link,
            "beats luck": np.abs(link) > np.quantile(luck, CHANCE),
        },
        features.columns,
    ).sort_values("link", ascending=False)


def _standard(values):
    return (values - values.mean(axis=0)) / values.std(axis=0)


def deep_cuts(crowd, songs, passages, count=10):
    """For the most played songs: the one closest in meaning that few people play."""
    known = crowd[crowd["song_id"].isin(passages.dropna(subset="about")["song_id"])]
    known = known.sort_values("plays", ascending=False).reset_index(drop=True)
    vectors = song_vectors(known["song_id"], passages)
    close = pd.DataFrame(vectors[:count] @ vectors.T).loc[
        :, known["plays"] < known["plays"].median()
    ]
    title = known["song_id"].map(songs.set_index("song_id")["title"])
    return pd.DataFrame({"hit": title[:count], "deep cut": title[close.idxmax(axis=1)].to_numpy()})
