"""Builds the corpus and saves it to data/processed."""

import argparse
import tomllib
from pathlib import Path

import pandas as pd

from stan.corpus.lyrics import build_lyrics
from stan.corpus.songs import build_songs
from stan.paths import PROCESSED

EVENTS = Path(__file__).parent / "events.toml"


def main():
    parser = argparse.ArgumentParser(prog="python -m stan.corpus", description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="fetch everything again")
    refresh = parser.parse_args().refresh

    songs, left_out = build_songs(refresh)
    lyrics, lines, words = build_lyrics(songs, refresh)
    tables = {
        "songs": songs,
        "left_out": left_out,
        "lyrics": lyrics,
        "lines": lines,
        "words": words,
        "events": pd.DataFrame(tomllib.loads(EVENTS.read_text())["events"]),
    }
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_parquet(PROCESSED / f"{name}.parquet", index=False)
        print(f"{name}: {len(table):,} rows")


if __name__ == "__main__":
    main()
