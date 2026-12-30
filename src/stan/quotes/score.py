"""Tests the links: with callbacks that people have written about, and against luck."""

import tomllib
from itertools import product
from pathlib import Path

import pandas as pd

from stan.quotes.links import MOST, count_others, find_passages, load_texts

KNOWN = tomllib.loads((Path(__file__).parent / "known.toml").read_text())["callbacks"]
# Rappers with many songs, to see how often two songs share a passage without quoting each other.
RAPPERS = (
    "2Pac,The Notorious B.I.G.,Jay-Z,Nas,Beastie Boys,N.W.A,Ice Cube,Kanye West,Lil Wayne,Drake,"
    "Kendrick Lamar,J. Cole,Wu-Tang Clan,Ludacris,Nicki Minaj,Logic"
).split(",")


def score_known(links, songs):
    """The known callbacks: how many bits each is worth if we find it, and what the models say."""
    quotes = links[(links["kind"] == "quote") & ~links["version"]].set_index(["newer", "older"])
    title = songs.set_index("song_id")["title"]
    rows = []
    for known in KNOWN:
        pair = known["newer"], known["older"]
        found = quotes.loc[pair] if pair in quotes.index else {}
        rows.append(
            {
                "newer song": title[known["newer"]],
                "older song": title[known["older"]],
                "found": f"{found['bits']:.0f} bits" if pair in quotes.index else "missed",
                "models agree": found["means_it"] if len(found) and found["answered"] else None,
            }
        )
    return pd.DataFrame(rows)


def score_luck(links, lines, others):
    """The share of the quotes that luck would explain, at the most.

    That is how often one of his songs shares such a passage with a song by another rapper, compared
    with how often it does with another song of his. Rappers do quote each other, so some of that
    isn't luck. A higher bar for `bits` doesn't lower the share.
    """
    his = [words for words, _ in load_texts(lines).values()]
    rap = others["artist"].isin(RAPPERS)
    theirs = others["words"][rap].tolist()
    pairs = list(product(range(len(theirs)), range(len(theirs), len(theirs) + len(his))))
    found = [passage for *_, passage in find_passages(theirs + his, his, pairs)]
    found = pd.DataFrame(found, columns=["rarest", "near"])
    by_luck = (count_others(found, others["words"][~rap]) <= MOST["quote"]).sum() / len(pairs)
    quotes = ((links["kind"] == "quote") & ~links["version"]).sum()
    return by_luck / (quotes / (len(his) * (len(his) - 1) / 2))
