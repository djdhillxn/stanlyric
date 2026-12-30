"""What fans believe, and how the data is held against it.

A belief only counts if it was written down before anyone saw the results. So whatever would give
one away stays hidden until the list is locked.
"""

import numpy as np

from stan.paths import ROOT

BELIEFS = ROOT / "docs" / "fan_priors.md"


def locked():
    """Whether the list of beliefs is final."""
    return "**Status: Locked" in BELIEFS.read_text()


def album_songs(songs):
    """The songs that a belief is about, unless it says otherwise: those on his 12 studio albums."""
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


def judge(measure, *groups):
    """The verdict on a belief, from a number that is above zero if the belief is right."""
    found = interval(measure, *groups)
    right, wrong = found["low"] > 0, found["high"] < 0
    return found | {
        "verdict": "confirmed" if right else "contradicted" if wrong else "not detected"
    }
