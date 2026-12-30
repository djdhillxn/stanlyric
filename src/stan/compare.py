"""Compares groups of songs, such as those from before and after a year."""

import numpy as np


def album_songs(songs):
    """The songs on his 12 studio albums, with their bonus tracks."""
    return songs[(songs["tier"] == 1) & (songs["album"] != "Slim Shady EP") & ~songs["is_skit"]]


def interval(measure, *groups):
    """What a function says about some groups of songs, with its 95% interval.

    The interval shows how much depends on a few songs. It comes from drawing the songs of each
    group again and again, some of them twice and others not at all.
    """
    rng = np.random.default_rng(0)
    draws = [measure(*(rng.choice(group, len(group)) for group in groups)) for _ in range(2000)]
    low, high = np.quantile(draws, [0.025, 0.975])
    return {"value": measure(*groups), "low": low, "high": high}
