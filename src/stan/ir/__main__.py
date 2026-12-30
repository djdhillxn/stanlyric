"""Searches Eminem's lyrics, and prepares the search page of the portfolio.

search    find the songs that a few remembered words are most likely from
ask       write the test queries down, for the notebook to make vectors of
evaluate  measure how often the search finds the right song
export    write the files for the page, after checking that no lyrics can be read from them
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from stan.ir.evaluate import evaluate, list_queries
from stan.ir.index import build_index, check_index
from stan.ir.insights import build_insights
from stan.ir.meaning import build_meaning, check_meaning, pack
from stan.ir.search import SCOPES, Search
from stan.paths import PROCESSED, ROOT
from stan.vectors import save_texts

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
    steps.add_parser("ask")
    steps.add_parser("evaluate")
    export = steps.add_parser("export")
    export.add_argument("--output-dir", type=Path, default=ROOT / "data" / "export")
    args = parser.parse_args()

    songs, lines, words = (
        pd.read_parquet(PROCESSED / f"{name}.parquet") for name in ("songs", "lines", "words")
    )
    # `python -m stan.meaning build` makes this one, once the models have answered.
    path = PROCESSED / "passages.parquet"
    passages = pd.read_parquet(path) if path.exists() else None
    if args.step == "search":
        print_results(Search(build_index(songs, lines, words)), " ".join(args.words), args.scope)
    elif args.step == "ask":
        path = save_texts("queries", list_queries(songs, lines)["text"])
        print(f"The test queries are in {path.relative_to(ROOT)}")
    elif args.step == "evaluate":
        print("How often a right song comes first / in the top 5:\n")
        print(evaluate(songs, lines, words, passages).to_string())
    elif args.step == "export":
        save_files(songs, lines, words, passages, args.output_dir)


def print_results(search, query, scope):
    """Print the ten best songs, and where in each one the words are."""
    for song, score in search.rank(query, scope)[:10]:
        facts = search.songs[song]
        first, _, start, last = search.locate(query, song)
        time = "" if start is None else f", from {int(start // 60)}:{int(start % 60):02}"
        print(f"{score:6.2f}  {facts['title']} ({facts['year']}), lines {first}-{last}{time}")


def save_files(songs, lines, words, passages, folder):
    """Write what the page needs, for assets/json/stanlyric in the portfolio.

    That is the index, the facts for the cards, and what the songs are about if that is known.
    """
    index = build_index(songs, lines, words)
    check_index(index, words)
    locked = "**Status: Locked" in BELIEFS.read_text()
    insights = build_insights(index, songs, lines, words, locked)
    files = {"stan_web_index": index, "stan_ir_insights": insights}
    if passages is not None:
        meaning = build_meaning(index, passages)
        check_meaning(meaning, index, lines)
        files["stan_web_meaning"] = pack(meaning)
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        # `default` is for numpy's whole numbers, which JSON doesn't know.
        text = json.dumps(content, default=int, ensure_ascii=False, separators=(",", ":"))
        (folder / f"{name}.json").write_text(text)
        print(f"{folder / name}.json: {len(text.encode()) / 1e6:.2f} MB")
    if passages is None:
        print("What the songs are about is left out until the models have said it.")
    if not locked:
        print(f"Albums and echoes are left out until {BELIEFS.relative_to(ROOT)} is locked.")


if __name__ == "__main__":
    main()
