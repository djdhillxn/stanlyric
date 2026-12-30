"""What the speed says about him, for the picture and the cards. Only lines count that are his."""

import numpy as np
import pandas as pd

from stan.compare import album_songs, interval
from stan.sections.performers import HIM

RANGE = {"value": "faster by", "low": "at least", "high": "at most"}


def find_his(speed):
    """The songs in which he raps for at least 15 seconds, by his lines alone."""
    return speed[speed["performer"] == HIM].dropna(subset="fastest_15")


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


def speed_by_album(speed, songs):
    """The syllables per second on each studio album: in a typical song, and at his fastest."""
    columns = ["song_id", "title", "album", "release_date"]
    his = find_his(speed).merge(album_songs(songs)[columns])
    by_album = his.groupby("album")
    fastest = his.loc[by_album["fastest_15"].idxmax()].set_index("album")
    table = pd.DataFrame(
        {
            "songs": by_album.size(),
            "typical song": by_album["rate"].median().round(1),
            "fastest 15 seconds": fastest["fastest_15"].round(1),
            "in": fastest["title"],
        }
    )
    return table.loc[by_album["release_date"].min().sort_values().index].reset_index()


def compare_speeds(speed, songs):
    """How many syllables per second faster he is later on, next to his guests, and as a guest."""
    his = find_his(speed).merge(songs[["song_id", "year", "tier"]])
    albums = his[his["song_id"].isin(album_songs(songs)["song_id"])]
    late = albums["rate"][albums["year"] >= 2013]
    early = albums["rate"][albums["year"].between(1999, 2010)]
    rows = {}
    if len(late) and len(early):
        found = interval(lambda late, early: np.median(late) - np.median(early), late, early)
        songs_used = {"songs": len(late) + len(early)}
        rows["from 2013 on than from 1999 to 2010, on his albums"] = songs_used | found

    people = speed.dropna(subset=["performer", "fastest_15"])
    guests = people[people["performer"] != HIM].groupby("song_id")["rate"].mean()
    own = his[his["tier"] < 3].groupby("year")["rate"].mean()
    away = his[his["tier"] == 3]
    differences = {
        "than his guests on the same song": his.set_index("song_id")["rate"] - guests,
        "as a guest than on his own songs of that year": away["rate"] - away["year"].map(own),
    }
    for name, difference in differences.items():
        if len(difference := difference.dropna()):
            rows[name] = {"songs": len(difference)} | interval(np.mean, difference)
    return pd.DataFrame(rows).T.rename(columns=RANGE)


def find_fastest_part(speed, songs, lines):
    """How often his fastest 15 seconds come in each third of a song that he performs alone.

    If they could be anywhere, that would be a third of the time.
    """
    his = find_his(speed).merge(songs[["song_id", "performers"]])
    alone = his[[list(names) == [HIM] for names in his["performers"]]].set_index("song_id")
    song = lines.groupby("song_id")
    first, last = song["start"].min(), song["end"].max() - 15
    place = ((alone["at_15"] - first) / (last - first)).dropna()
    thirds = pd.cut(place, [-0.01, 1 / 3, 2 / 3, 1], labels=["first", "second", "last"])
    counts = thirds.value_counts(sort=False)
    return pd.DataFrame({"songs": counts, "share": counts / len(place)}).rename_axis("third")


def by_mood(lines, passages):
    """How much faster he is in each mood than in the rest of the same song."""
    his = lines[lines["performer"] == HIM].assign(seconds=lambda rows: rows["end"] - rows["start"])
    moods = passages.dropna(subset="mood")[["song_id", "mood", "lines"]].explode("lines")
    his = his.merge(moods, left_on=["song_id", "line"], right_on=["song_id", "lines"])
    his = his.groupby(["song_id", "mood"])[["syllables", "seconds"]].sum()
    rest = his.groupby("song_id").transform("sum") - his
    rest = rest[rest["syllables"] > 0]  # some songs have only one mood
    pace, other = his["syllables"] / his["seconds"], rest["syllables"] / rest["seconds"]
    faster = (pace / other - 1).dropna()
    rows = {
        mood: {"songs": len(song)} | interval(np.mean, song)
        for mood, song in faster.groupby("mood")
    }
    return pd.DataFrame(rows).T.rename(columns=RANGE).sort_values("faster by", ascending=False)
