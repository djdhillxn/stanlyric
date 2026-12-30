"""Collects what the picture of speed shows: is it a fast beat or a fast mouth?"""

import numpy as np

from stan.page import DOTS, draw
from stan.speed.facts import find_his

BEATS = 57, 123  # per minute
CURVES = [3, 4, 5, 6, 8]  # syllables per second
NAMED = 5  # songs at each end


def draw_speed(speed, songs):
    """Save the picture as data/export/speed.html."""
    draw(DOTS, collect(speed, songs), "speed")


def collect(speed, songs):
    """Two views of the songs that he raps on: against the beat, and the fastest part."""
    his = find_his(speed).sort_values("rate", ascending=False)
    his = his.assign(title=his["song_id"].map(songs.set_index("song_id")["title"]))
    on_beat = his.dropna(subset="per_beat")
    top = np.ceil(on_beat["per_beat"].max())
    tempos = np.linspace(*BEATS, 40)
    fastest = np.ceil(his["fastest_15"].max())
    return [
        {
            "name": "The beat or his mouth?",
            "about": "Songs to the right have a fast beat. In songs further up, he fits more into "
            "every beat. Along a curve he raps equally fast.",
            "x": _axis("Beats per minute", *BEATS, range(60, 121, 10)),
            "y": _axis("Syllables per beat", 1, top, range(1, 20)),
            "curves": [
                {
                    "label": f"{rate} per second",
                    "points": [[t, 60 * rate / t] for t in tempos if 1 <= 60 * rate / t <= top],
                }
                for rate in CURVES
            ],
            "dots": _dots(on_beat, "tempo", "per_beat"),
        },
        {
            "name": "The whole song or one burst?",
            "about": "Songs to the right are fast from start to end. Songs far above the line save "
            "it for one part.",
            "x": _axis("Syllables per second in the whole song", 2, fastest, range(2, 20)),
            "y": _axis("In the fastest 15 seconds", 2, fastest, range(2, 20)),
            "curves": [{"label": "", "points": [[2, 2], [fastest, fastest]]}],
            "dots": _dots(his, "rate", "fastest_15"),
        },
    ]


def _axis(label, low, high, ticks):
    return {"label": label, "low": low, "high": high, "ticks": [[n, str(n)] for n in ticks]}


def _dots(songs, x, y):
    """A dot for each song. Those that stand out get their title."""
    named = {
        *songs[y].nlargest(NAMED).index,
        *songs[x].nlargest(NAMED).index,
        *songs[y].nsmallest(NAMED).index,
    }
    return [
        {
            "title": song.title,
            "x": round(getattr(song, x), 2),
            "y": round(getattr(song, y), 2),
            "named": song.Index in named,
            "note": _describe(song),
        }
        for song in songs.itertuples()
    ]


def _describe(song):
    minutes, seconds = divmod(int(song.at_15), 60)
    note = f"{song.rate:.1f} syllables per second, and {song.fastest_15:.1f} in the fastest 15 "
    note += f"seconds, from {minutes}:{seconds:02}."
    return note if np.isnan(song.tempo) else f"{note} {song.tempo:.0f} beats per minute."
