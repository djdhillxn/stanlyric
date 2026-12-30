"""Tests the links: with callbacks that people have written about, against luck, and by hand."""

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
STRONGEST = 60  # links, which the fan goes over first


def score_known(links, songs):
    """The known callbacks, and how many bits those are worth that we find."""
    quotes = links[(links["kind"] == "quote") & ~links["version"]]
    bits = quotes.set_index(["newer", "older"])["bits"]
    title = songs.set_index("song_id")["title"]
    return pd.DataFrame(
        {
            "newer song": title[known["newer"]],
            "older song": title[known["older"]],
            "bits": bits.get((known["newer"], known["older"])),
        }
        for known in KNOWN
    )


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


def score_by_hand(links):
    """How many links he means according to the fan, and how often the models agree with that."""
    answered = links.dropna(subset="answer")
    means_it = answered["answer"] != "no"
    agree = ((answered["judged"] == "callback") == means_it).where(answered["judged"].notna())
    quote = answered["kind"] == "quote"
    strong = answered.index.isin(links.index[links["his"] & (links["kind"] == "quote")][:STRONGEST])
    groups = {
        f"{STRONGEST} strongest quotes": strong,
        "other quotes": quote & ~strong,
        "titles": answered["kind"] == "title",
        "albums": answered["kind"] == "album",
    }
    return pd.DataFrame(
        {
            name: {
                "checked": group.sum(),
                "he means it": means_it[group].mean(),
                "new to the fan": (answered["answer"] == "new")[group].mean(),
                "models agree": agree[group].mean(),
            }
            for name, group in groups.items()
        }
    ).T
