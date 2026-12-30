"""Finds out which of his songs call back to older ones. The steps, in order:

build  compare every two songs, and write the questions for the models
label  say which links he means, in the browser
score  test the links, and show what they say about him
draw   draw the web of quotes
"""

import argparse

import pandas as pd

from stan.beliefs import locked
from stan.jobs import save_job
from stan.paths import PROCESSED, ROOT
from stan.quotes.ask import JOB, add_answers, ask_all
from stan.quotes.facts import (
    lasting_phrases,
    most_quoted,
    named_albums,
    quotes_over_time,
    rewritten,
)
from stan.quotes.label import label
from stan.quotes.links import find_links, load_others
from stan.quotes.picture import draw_quotes
from stan.quotes.score import score_by_hand, score_known, score_luck


def main():
    parser = argparse.ArgumentParser(
        prog="python -m stan.quotes",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("step", choices=["build", "label", "score", "draw"])
    step = parser.parse_args().step

    songs = pd.read_parquet(PROCESSED / "songs.parquet")
    lines = pd.read_parquet(PROCESSED / "lines.parquet")
    lines = lines[~lines["song_id"].isin(songs.loc[songs["is_skit"], "song_id"])]
    path = PROCESSED / "quotes.parquet"
    if step == "build":
        links = find_links(songs, lines, load_others())
        links.to_parquet(path, index=False)
        questions = ask_all(links, songs, lines)
        print(f"{len(links)} links, {len(questions)} of them surely between his own words")
        print(f"The questions about those are in {save_job(JOB, questions).relative_to(ROOT)}")
        return

    if not path.exists():
        raise SystemExit("Nothing to work with yet. Run `python -m stan.quotes build` first.")
    if step != "score" and not locked():
        raise SystemExit("This would give away belief 18. Lock docs/fan_priors.md first.")
    links = add_answers(pd.read_parquet(path), songs, lines)
    if step == "label":
        label(links, songs)
    elif step == "score":
        print_scores(links, songs, lines)
    elif step == "draw":
        draw_quotes(links, songs, lines)


def print_scores(links, songs, lines):
    known = score_known(links, songs)
    print(f"Found {known['bits'].count()} of {len(known)} callbacks that people wrote about:\n")
    print(known.to_string(index=False, na_rep="missed"))
    luck = score_luck(links, lines, load_others())
    print(f"\nLuck would explain at most {luck:.0%} of the quotes")
    if links["answer"].notna().any():
        print(f"\nAs checked by hand:\n\n{score_by_hand(links).round(2).to_string(na_rep='')}")
    if not locked():
        print("\nWhat the links say about him is hidden until docs/fan_priors.md is locked.")
    elif links["means_it"].notna().any():
        print_facts(links, songs, lines)


def print_facts(links, songs, lines):
    for heading, table in [
        ("The songs he quotes most", most_quoted(links, songs)),
        ("The songs he wrote twice", rewritten(links, songs)),
        ("The albums he names", named_albums(links)),
        ("Belief 18, as the change in ten years", quotes_over_time(links, songs, lines)),
    ]:
        print(f"\n{heading}:\n\n{table.round(2).to_string()}")
    print("\nPhrases that come back in several songs:\n")
    for titles in lasting_phrases(links, songs):
        print(f"- {', '.join(titles)}")


if __name__ == "__main__":
    main()
