"""Collects what the picture of the crowd shows: the singles that listeners would have picked."""

import numpy as np

from stan.crowd.facts import ENOUGH, pick_singles
from stan.page import DOTS, draw

APART = 0.18  # doublings. Dots closer than this don't fit side by side


def draw_crowd(crowd, songs):
    """Save the picture as data/export/crowd.html."""
    draw(DOTS, collect(crowd, songs), "crowd")


def collect(crowd, songs):
    """Two views: every album with its songs by plays, and which songs people come back to."""
    return [_show_singles(pick_singles(crowd, songs)), _show_replays(crowd, songs)]


def _show_singles(albums):
    names = albums.groupby("album")["release_date"].min().sort_values().index.tolist()
    kept = (albums["single"] & albums["crowd_single"]).sum()
    low, high = np.floor(albums["pick"].min()), np.ceil(albums["pick"].max())
    ticks = {-6: "1/64", -4: "1/16", -2: "1/4", 0: "usual", 2: "4 times", 4: "16 times"}
    dots = []
    for album, rows in albums.sort_values("pick").groupby("album"):
        levels = [-np.inf, -np.inf, -np.inf]  # where the last dot of each level is
        for song in rows.itertuples():
            level = next((n for n in range(3) if song.pick - levels[n] > APART), np.argmin(levels))
            levels[level] = song.pick
            dots.append(
                {
                    "title": song.title,
                    "x": round(song.pick, 2),
                    "y": names.index(album) + [0, 0.17, -0.17][level],
                    "marks": " ".join(["ring"] * song.single + ["lit"] * song.crowd_single),
                    "named": bool(song.crowd_single and not song.single),
                    "note": _describe(song),
                }
            )
    return {
        "name": "The crowd's singles",
        "about": "Every song of his studio albums, by how often it is played compared with what is "
        "usual for its place on the album. If the crowd had picked the singles, it would have kept "
        f"{kept} of the {albums['single'].sum()} real ones.",
        "x": {
            "label": "Plays against the usual",
            "low": low,
            "high": high,
            "ticks": list(ticks.items()),
        },
        "y": {"names": names},
        "key": [["ring", "Released as a single"], ["lit", "The crowd's choice"]],
        "dots": dots,
    }


def _describe(song):
    note = f"played {2**song.pick:.2g} times as often as usual for its place on {song.album}. "
    note += "It was a single" if song.single else "It was never a single"
    if not np.isnan(song.us_peak):
        note += f" and reached number {song.us_peak:.0f} in the US"
    if not np.isnan(song.us_award):
        note += f". Its award in the US stands for {song.us_award:g} million copies"
    return note + "."


def _show_replays(crowd, songs):
    known = crowd[crowd["listeners"] >= ENOUGH].merge(songs[["song_id", "title"]])
    x, y = np.log2(known["listeners"]), np.log2(known["replays"])
    usual = np.polyfit(x, y - known["repeat"], 1)  # `repeat` is how far a song is from this line
    ends = [x.min(), x.max()]
    named = {*known["repeat"].nlargest(6).index, *known["repeat"].nsmallest(4).index}
    return {
        "name": "On repeat",
        "about": "Songs to the right have more listeners. In songs further up, every listener "
        "plays the song more often. The line is what is usual.",
        "x": _doublings("Listeners", x, [1000, 4000, 16000, 64000]),
        "y": _doublings("Plays per listener", y, [2, 4, 8, 16, 32]),
        "curves": [{"label": "", "points": [[at, np.polyval(usual, at)] for at in ends]}],
        "dots": [
            {
                "title": song.title,
                "x": round(x[song.Index], 2),
                "y": round(y[song.Index], 2),
                "named": song.Index in named,
                "note": f"{song.listeners:,} listeners played it {song.replays:.1f} times each.",
            }
            for song in known.itertuples()
        ],
    }


def _doublings(label, values, ticks):
    ticks = [[np.log2(tick), f"{tick:,}"] for tick in ticks]
    return {"label": label, "low": values.min() - 0.3, "high": values.max() + 0.3, "ticks": ticks}
