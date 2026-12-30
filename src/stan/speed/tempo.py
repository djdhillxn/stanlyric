"""Finds the tempo of a song without a recording, from when its lines and words start.

Lines tend to start at the same point in the bar, so at the right tempo they fall into step.
`tempos.csv` has what AcousticBrainz measured before it closed, as a second opinion.
"""

from pathlib import Path

import numpy as np
import pandas as pd

THEIRS = pd.read_csv(Path(__file__).with_name("tempos.csv"), index_col="song_id")["bpm"]
TEMPOS = np.arange(58, 122, 0.1)  # beats per minute
# How much each length counts, in beats: lines take a bar or so, and words half a beat or so.
LINES = {4: 1, 2: 0.5, 8: 0.5}
WORDS = {1: 1, 0.5: 1, 0.25: 1}
NEAR = 2  # beats per minute. Tempos this close belong to the same peak
CLEAR = 1.3  # how much better a tempo has to fit than the next one, without a second opinion
SAME = 0.02  # two tempos may differ this much


def add_tempo(speed, lines, words):
    """Add the tempo of each song where we can trust it, and the syllables per beat.

    We trust it if AcousticBrainz agrees, or if ours is clear and AcousticBrainz has none.
    """
    tempos = find_tempos(lines, words)
    alone = tempos["theirs"].isna() & (tempos["clear"] >= CLEAR)
    tempo = tempos["ours"].where(alone | agree(tempos["ours"], tempos["theirs"]))
    speed = speed.assign(tempo=speed["song_id"].map(tempo))
    return speed.assign(per_beat=speed["rate"] * 60 / speed["tempo"])


def find_tempos(lines, words):
    """The tempo of each song from its lines and words, how clear it is, and the second opinion."""
    starts = {song: part.to_numpy() for song, part in words.groupby("song_id")["start"]}
    found = {
        song: _find_tempo(part.unique(), starts.get(song))
        for song, part in lines.groupby("song_id")["start"]
    }
    return pd.DataFrame(found, index=["ours", "clear"]).T.assign(theirs=THEIRS)


def _find_tempo(lines, words):
    """The tempo that fits best, and how much better it fits than the next best."""
    fit = sum(count * strength(lines, beats) for beats, count in LINES.items())
    if words is not None:
        fit += sum(count * strength(words, beats) for beats, count in WORDS.items())
    peaks = np.flatnonzero((fit[1:-1] >= fit[:-2]) & (fit[1:-1] >= fit[2:])) + 1
    best = peaks[fit[peaks].argmax()]
    others = peaks[np.abs(TEMPOS[peaks] - TEMPOS[best]) > NEAR]
    return TEMPOS[best], fit[best] / fit[others].max(initial=0.01)


def strength(starts, beats):
    """How well some starts fall into step at each tempo, if there is one every so many beats.

    It is 1 if they are all in step, and close to 0 if they are anywhere.
    """
    period = 60 * beats / TEMPOS
    return np.abs(np.exp(2j * np.pi * starts[:, None] / period).mean(axis=0))


def agree(one, other):
    """Whether tempos are the same. Programs often take double or half of what people hear."""
    doublings = np.log2(one / other)
    return (doublings - doublings.round().clip(-1, 1)).abs() < np.log2(1 + SAME)
