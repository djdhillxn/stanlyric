"""What the links say about him, for the picture and the cards. Only links count that he means."""

import numpy as np
import pandas as pd

from stan.beliefs import album_songs, judge
from stan.sections.performers import find_performers

SEVERAL = 3  # songs that a phrase must be in, to say that he can't let go of it


def most_quoted(links, songs, count=10):
    """The older songs that the most newer ones point back to."""
    meant = find_meant(links).drop_duplicates(["newer", "older"])
    title = songs.set_index("song_id")["title"]
    return meant["older"].map(title).value_counts().head(count).rename_axis("song").rename("times")


def lasting_phrases(links, songs):
    """The songs that share a phrase he comes back to, for each one that is in several."""
    quotes = find_meant(links).query("kind == 'quote'")
    order = songs.sort_values(["release_date", "disc", "track"]).set_index("song_id")["title"]
    groups = [{*group["newer"], *group["older"]} for _, group in quotes.groupby("phrase")]
    return [order[order.index.isin(group)].tolist() for group in groups if len(group) >= SEVERAL]


def rewritten(links, songs):
    """The songs he wrote twice, with how much of the shorter one is in both."""
    title = songs.set_index("song_id")["title"]
    twice = links[links["version"] & (links["share"] > 0.1)]
    names = {column: twice[column].map(title) for column in ("newer", "older")}
    return pd.DataFrame(names | {"share": twice["share"]}).sort_values("share", ascending=False)


def named_albums(links):
    """How often he names each older album, and how he speaks of it."""
    named = find_meant(links).query("kind == 'album'")
    counts = pd.crosstab(named["older"], named["tone"])
    return counts.assign(times=named["older"].value_counts()).sort_values("times", ascending=False)


def quotes_over_time(links, songs, lines):
    """Belief 18: does he quote his old songs more and more? The change in ten years.

    A late song has far more to quote than an early one, so there are two ways to count. Songs
    count once we know who performs every line.
    """
    dates = songs.loc[~songs["is_skit"], "release_date"]
    known = find_performers(songs, lines).map(bool).groupby(lines["song_id"]).all()
    albums = album_songs(songs)
    albums = albums.assign(older=[(dates < date).sum() for date in albums["release_date"]])
    albums = albums[albums["song_id"].map(known).eq(True) & (albums["older"] > 0)]
    meant = find_meant(links).query("kind != 'album'").groupby("newer")["older"].nunique()
    times = albums["song_id"].map(meant).fillna(0)
    days = pd.to_datetime(albums["release_date"], format="ISO8601").dt  # some are just a year
    years = days.year + days.day_of_year / 365
    ways = {"quotes per song": times, "quotes per 100 older songs": 100 * times / albums["older"]}
    return pd.DataFrame({way: judge(_change, np.c_[years, n]) for way, n in ways.items()}).T


def _change(points):
    """How much a number grows in ten years, by a straight line through the songs."""
    return 10 * np.polyfit(points[:, 0], points[:, 1], 1)[0]


def find_meant(links):
    """The links between two songs of his, or from one to an album, that he put there on purpose."""
    return links[links["means_it"].eq(True) & links["his"] & ~links["version"]]
