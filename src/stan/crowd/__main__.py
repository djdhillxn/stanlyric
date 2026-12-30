"""Finds out which of his songs people play, and what those have in common. The steps, in order:

build  put together the plays, singles, chart peaks and awards
score  test the plays, and show what they say about his songs
draw   draw the singles that the crowd would have picked
"""

import argparse

import pandas as pd

from stan.crowd.build import build_crowd
from stan.crowd.facts import deep_cuts, find_features, never_singles, on_repeat, what_lasts
from stan.crowd.picture import draw_crowd
from stan.crowd.score import score_crowd
from stan.paths import PROCESSED


def main():
    parser = argparse.ArgumentParser(
        prog="python -m stan.crowd",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("step", choices=["build", "score", "draw"])
    step = parser.parse_args().step

    songs = pd.read_parquet(PROCESSED / "songs.parquet")
    songs = songs[~songs["is_skit"]]
    path = PROCESSED / "crowd.parquet"
    if step == "build":
        crowd = build_crowd(songs)
        crowd.to_parquet(path, index=False)
        print(f"crowd: {len(crowd)} songs, {crowd['pick'].count()} of them on his studio albums")
        return
    if not path.exists():
        raise SystemExit("Nothing to work with yet. Run `python -m stan.crowd build` first.")
    crowd = pd.read_parquet(path)
    if step == "score":
        print_scores(crowd, songs)
    elif step == "draw":
        draw_crowd(crowd, songs)


def print_scores(crowd, songs):
    for check, result in score_crowd(crowd, songs).items():
        print(f"{check}: {result}")

    lines = pd.read_parquet(PROCESSED / "lines.parquet")
    lines = lines[lines["song_id"].isin(songs["song_id"])]
    # `python -m stan.meaning build` makes these two, once the models have answered.
    paths = [PROCESSED / f"{name}.parquet" for name in ("passages", "topics")]
    about = [pd.read_parquet(path) for path in paths if path.exists()]
    tables = {
        "What makes a song last that was never a single": what_lasts(
            find_features(songs, lines, *about), crowd, songs
        ),
        "Never a single, but sold the most": never_singles(crowd, songs),
        "On repeat": on_repeat(crowd, songs),
    }
    if about:
        tables["Love this hit? Try this deep cut"] = deep_cuts(crowd, songs, about[0])
    for heading, table in tables.items():
        print(f"\n{heading}:\n\n{table.round(2).to_string()}")


if __name__ == "__main__":
    main()
