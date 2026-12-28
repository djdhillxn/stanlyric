"""How words sound, from the CMU Pronouncing Dictionary (open data)."""

import requests

from stan.paths import RAW
from stan.sources.client import USER_AGENT

# The version is pinned, so that the sounds can't change between builds.
VERSION = "74790861f652b15e4ac49015a90074ad62a27690"
URL = f"https://raw.githubusercontent.com/cmusphinx/cmudict/{VERSION}/cmudict.dict"


def load_sounds():
    """The usual sounds of each word, such as "S T AE1 N" for "stan"."""
    saved = RAW / "cmudict" / f"{VERSION}.txt"
    if not saved.exists():
        reply = requests.get(URL, headers={"User-Agent": USER_AGENT}, timeout=60)
        reply.raise_for_status()
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_text(reply.text)
    entries = (line.split(" #")[0].split(" ", 1) for line in saved.read_text().splitlines())
    # Less common ways to say a word are listed as "word(2)" and so on.
    return {word: sounds for word, sounds in entries if "(" not in word}
