"""What the speed says about him, for the picture and the cards. Only lines count that are his."""

import numpy as np
import pandas as pd

from stan.beliefs import album_songs, interval, judge
from stan.sections.performers import HIM


def fastest_songs(speed, songs, count=10):
    """The songs with his fastest 15 seconds, in syllables per second, and when those start.

    Next to them are the fastest 30 seconds, and how many words he raps in the whole song.
    """
    his = find_his(speed).sort_values("fastest_15", ascending=False).head(count)
    at = his["at_15"].astype(int)
    return pd.DataFrame(
        {
            "song": his["song_id"].map(songs.set_index("song_id")["title"]),
            "in 15 seconds": his["fastest_15"].round(1),
            "from": (at // 60).astype(str) + ":" + (at % 60).astype(str).str.zfill(2),
            "in 30 seconds": his["fastest_30"].round(1),
            "words": his["words"].astype(int),
        }
    )


def at_the_end(speed, songs, lines):
    """How often the fastest part is in the last third of a song that he performs alone.

    If it could be anywhere, that would be a third of the time.
    """
    alone = songs["song_id"][[list(people) == [HIM] for people in songs["performers"]]]
    at = find_his(speed).set_index("song_id")["at_15"]
    song = lines.groupby("song_id")
    first, last = song["start"].min(), song["end"].max() - 15
    place = ((at[at.index.isin(alone)] - first) / (last - first)).dropna()
    return interval(lambda places: (places > 2 / 3).mean(), place)


def by_mood(lines, passages):
    """How much faster he is in each mood than in the rest of the same song."""
    his = lines[lines["performer"] == HIM].assign(seconds=lambda rows: rows["end"] - rows["start"])
    moods = passages.dropna(subset="mood")[["song_id", "mood", "lines"]].explode("lines")
    his = his.merge(moods, left_on=["song_id", "line"], right_on=["song_id", "lines"])
    his = his.groupby(["song_id", "mood"])[["syllables", "seconds"]].sum()
    whole = his.groupby("song_id").transform("sum")
    rest = (whole - his).where(his.groupby("song_id")["seconds"].transform("size") > 1)
    faster = (
        his["syllables"] / his["seconds"] / (rest["syllables"] / rest["seconds"]) - 1
    ).dropna()
    rows = {
        mood: interval(np.mean, song) | {"songs": len(song)}
        for mood, song in faster.groupby("mood")
    }
    return pd.DataFrame(rows).T.sort_values("value", ascending=False)


def against_guests(speed):
    """How many syllables per second he is ahead of the other rappers on the same song."""
    people = speed.dropna(subset=["performer", "fastest_15"])
    guests = people[people["performer"] != HIM].groupby("song_id")["rate"].mean()
    ahead = (find_his(people).set_index("song_id")["rate"] - guests).dropna()
    return interval(np.mean, ahead) | {"songs": len(ahead)}


def over_time(speed, songs):
    """Belief 15: does he rap faster from 2013 on?"""
    albums = find_his(speed).merge(album_songs(songs)[["song_id", "year"]])
    early, late = (
        albums["rate"][albums["year"].between(*years)] for years in ((1999, 2010), (2013, 2024))
    )
    return judge(lambda late, early: np.median(late) - np.median(early), late, early)


def as_a_guest(speed, songs):
    """Half of belief 24: is he faster on other people's songs than on his own of the same year?"""
    his = find_his(speed).merge(songs[["song_id", "year", "tier"]])
    own = his[his["tier"] < 3].groupby("year")["rate"].mean()
    guest = his[his["tier"] == 3]
    return judge(np.mean, (guest["rate"] - guest["year"].map(own)).dropna())


def find_his(speed):
    """The songs in which he raps for at least 15 seconds, by his lines alone."""
    return speed[speed["performer"] == HIM].dropna(subset="fastest_15")
