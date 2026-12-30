"""Tests the speed against published records, and the tempo against AcousticBrainz."""

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from stan.speed.rate import fastest
from stan.speed.tempo import agree

RECORDS = tomllib.loads((Path(__file__).parent / "records.toml").read_text())["records"]


def score_records(songs, lines):
    """How many words or syllables we count where someone published a number."""
    title = songs.set_index("song_id")["title"]
    rows = []
    for record in RECORDS:
        song = lines[lines["song_id"] == record["song"]]
        ours, _ = fastest(song, record["seconds"], record["unit"])
        names = {"song": title[record["song"]], "seconds": record["seconds"], "of": record["unit"]}
        rows.append(names | {"ours": round(ours), "published": record["count"]})
    table = pd.DataFrame(rows)
    return table.assign(difference=table["ours"] / table["published"] - 1)


def score_tempos(tempos):
    """How often our tempo is that of AcousticBrainz, and how often it would be by luck."""
    ours, theirs = (tempos.dropna(subset="theirs")[name] for name in ("ours", "theirs"))
    shuffled = (theirs.sample(frac=1, random_state=seed).set_axis(ours.index) for seed in range(20))
    luck = np.mean([agree(ours, other).mean() for other in shuffled])
    return {"songs": len(ours), "the same": agree(ours, theirs).mean(), "by luck": luck}
