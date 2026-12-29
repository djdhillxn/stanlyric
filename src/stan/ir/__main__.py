"""Searches Eminem's lyrics, and prepares the search page of the portfolio.

search    find the songs that a few remembered words are most likely from
evaluate  measure how often the search finds the right song
export    write the page's two files, after checking that no lyrics can be read from them
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from stan.ir.evaluate import evaluate
from stan.ir.index import build_index, check_index
from stan.ir.insights import build_insights
from stan.ir.search import SCOPES, Search
from stan.paths import PROCESSED, ROOT

BELIEFS = ROOT / "docs" / "fan_priors.md"


def main():
    parser = argparse.ArgumentParser(
        prog="python -m stan.ir",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    steps = parser.add_subparsers(dest="step", required=True)
    search = steps.add_parser("search")
    search.add_argument("words", nargs="+")
    search.add_argument("--scope", choices=SCOPES, default="songs")
    steps.add_parser("evaluate")
    export = steps.add_parser("export")
    export.add_argument("--output-dir", type=Path, default=ROOT / "data" / "export")
    args = parser.parse_args()

    songs, lines, words = (
        pd.read_parquet(PROCESSED / f"{name}.parquet") for name in ("songs", "lines", "words")
    )
    if args.step == "search":
        print_results(Search(build_index(songs, lines, words)), " ".join(args.words), args.scope)
    elif args.step == "evaluate":
        print("How often the right song comes first / in the top 5:\n")
        print(evaluate(songs, lines, words).to_string())
    elif args.step == "export":
        save_files(songs, lines, words, args.output_dir)


def print_results(search, query, scope):
    """Print the ten best songs, and where in each one the words are."""
    for song, score in search.rank(query, scope)[:10]:
        facts = search.songs[song]
        first, _, start, last = search.locate(query, song)
        time = "" if start is None else f", from {int(start // 60)}:{int(start % 60):02}"
        print(f"{score:6.2f}  {facts['title']} ({facts['year']}), lines {first}-{last}{time}")


def save_files(songs, lines, words, folder):
    """Write the index and the facts for the cards, for assets/json/stanlyric in the portfolio."""
    index = build_index(songs, lines, words)
    check_index(index, words)
    locked = "**Status: Locked" in BELIEFS.read_text()
    insights = build_insights(index, songs, lines, words, locked)
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in {"stan_web_index": index, "stan_ir_insights": insights}.items():
        # `default` is for numpy's whole numbers, which JSON doesn't know.
        text = json.dumps(content, default=int, ensure_ascii=False, separators=(",", ":"))
        (folder / f"{name}.json").write_text(text)
        print(f"{folder / name}.json: {len(text.encode()) / 1e6:.2f} MB")
    if not locked:
        print(f"Albums and echoes are left out until {BELIEFS.relative_to(ROOT)} is locked.")


if __name__ == "__main__":
    main()
