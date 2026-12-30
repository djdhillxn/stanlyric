"""What the links say about him, for the picture and the cards. Only links count that he means."""

import numpy as np
import pandas as pd

from stan.compare import album_songs, interval
from stan.sections.performers import find_performers

SEVERAL = 3  # songs that a phrase must be in, to say that he can't let go of it


def find_meant(links):
    """The links between two songs of his, or from one to an album, that he put there on purpose."""
    return links[links["means_it"] & links["his"] & ~links["version"]]


def most_quoted(links, songs, count=10):
    """The older songs that the most newer ones point back to."""
    title = songs.set_index("song_id")["title"]
    older = find_meant(links).drop_duplicates(["newer", "older"])["older"].map(title)
    return older.value_counts().head(count).rename_axis("song").reset_index(name="quoted in")


def lasting_phrases(links, songs):
    """The songs that share a phrase he comes back to, for each one that is in several."""
    quotes = find_meant(links).query("kind == 'quote'")
    order = songs.sort_values(["release_date", "disc", "track"]).set_index("song_id")["title"]
    groups = [{*group["newer"], *group["older"]} for _, group in quotes.groupby("phrase")]
    groups = sorted((group for group in groups if len(group) >= SEVERAL), key=len, reverse=True)
    titles = [", ".join(order[order.index.isin(group)]) for group in groups]
    return pd.DataFrame({"songs with the same phrase": titles})


def rewritten(links, songs):
    """The songs he wrote twice, with how much of the shorter one is in both."""
    title = songs.set_index("song_id")["title"]
    twice = links[links["version"] & (links["share"] > 0.1)].sort_values("share", ascending=False)
    names = {column: twice[column].map(title) for column in ("newer", "older")}
    return pd.DataFrame(names | {"in both": twice["share"].map("{:.0%}".format)})


def named_albums(links):
    """How often he names each older album, and how he speaks of it."""
    named = find_meant(links).query("kind == 'album'")
    counts = pd.crosstab(named["older"], named["tone"]).rename_axis(None, axis=1)
    counts.insert(0, "named in", named["older"].value_counts())
    return counts.sort_values("named in", ascending=False).rename_axis("album").reset_index()


def quotes_by_album(links, songs, lines):
    """How often the songs of each album quote older ones, and the change in ten years.

    A late song has far more to quote than an early one, so there are two ways to count. Songs
    count once we know who performs every line.
    """
    dates = songs["release_date"]
    known = find_performers(songs, lines).map(bool).groupby(lines["song_id"]).all()
    albums = album_songs(songs)
    albums = albums.assign(older=[(dates < date).sum() for date in albums["release_date"]])
    albums = albums[albums["song_id"].map(known).eq(True) & (albums["older"] > 0)]
    meant = find_meant(links).query("kind != 'album'").groupby("newer")["older"].nunique()
    times = albums["song_id"].map(meant).fillna(0)
    ways = {"per song": times, "per 100 older songs": 100 * times / albums["older"]}

    days = pd.to_datetime(albums["release_date"], format="ISO8601").dt  # some are just a year
    years = days.year + days.day_of_year / 365
    change = {way: interval(_change, np.c_[years, count]) for way, count in ways.items()}
    by_album = albums.assign(**ways).groupby("album")
    table = by_album.agg(songs=("title", "size"), **{way: (way, "mean") for way in ways})
    table = table.loc[by_album["release_date"].min().sort_values().index].reset_index()
    names = {"value": "more in ten years", "low": "at least", "high": "at most"}
    return table, pd.DataFrame(change).T.rename(columns=names)


def _change(points):
    """How much a number grows in ten years, by a straight line through the songs."""
    return 10 * np.polyfit(points[:, 0], points[:, 1], 1)[0]
