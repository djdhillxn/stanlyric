"""Measures how fast he raps, and how much of that is the beat. The steps, in order:

build  measure the speed and the tempo of every song with timed lines
score  test both, and show what they say about him
draw   draw his songs by their beat and by how much he fits into it
"""

import argparse

import pandas as pd

from stan.beliefs import locked
from stan.paths import PROCESSED
from stan.speed.facts import (
    against_guests,
    as_a_guest,
    at_the_end,
    by_mood,
    fastest_songs,
    over_time,
)
from stan.speed.picture import draw_speed
from stan.speed.rate import measure, time_lines
from stan.speed.score import score_records, score_tempos
from stan.speed.tempo import add_tempo, find_tempos


def main():
    parser = argparse.ArgumentParser(
        prog="python -m stan.speed",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("step", choices=["build", "score", "draw"])
    step = parser.parse_args().step

    songs = pd.read_parquet(PROCESSED / "songs.parquet")
    lines = pd.read_parquet(PROCESSED / "lines.parquet")
    lines = time_lines(songs, lines[~lines["song_id"].isin(songs["song_id"][songs["is_skit"]])])
    words = pd.read_parquet(PROCESSED / "words.parquet", columns=["song_id", "start", "ad_lib"])
    words = words[~words["ad_lib"]].dropna(subset="start")
    path = PROCESSED / "speed.parquet"
    if step == "build":
        speed = add_tempo(measure(lines), lines, words)
        speed.to_parquet(path, index=False)
        whole = speed[speed["performer"].isna()]
        print(f"speed: {len(whole)} songs, {whole['tempo'].count()} of them with a tempo")
        return
    if not path.exists():
        raise SystemExit("Nothing to work with yet. Run `python -m stan.speed build` first.")
    speed = pd.read_parquet(path)
    if step == "score":
        print_scores(speed, songs, lines, words)
    elif not locked():
        raise SystemExit("This would give away belief 15. Lock docs/fan_priors.md first.")
    elif step == "draw":
        draw_speed(speed, songs)


def print_scores(speed, songs, lines, words):
    records = score_records(songs, lines)
    print("Our counts against published ones:\n")
    print(records.to_string(index=False, formatters={"difference": "{:+.1%}".format}))
    tempos = score_tempos(find_tempos(lines, words))
    print(
        f"\nOur tempo is that of AcousticBrainz in {tempos['agree']:.0%} of {tempos['songs']} songs"
    )
    print(f"By luck it would be in {tempos['luck']:.0%}")
    if not locked():
        print("\nWhat this says about him is hidden until docs/fan_priors.md is locked.")
        return

    results = {
        "Fastest part in the last third of a song (luck: 0.33)": at_the_end(speed, songs, lines),
        "Syllables per second ahead of his guests": against_guests(speed),
        "Belief 15: faster from 2013 on": over_time(speed, songs),
        "Belief 24, first half: faster as a guest": as_a_guest(speed, songs),
    }
    print(f"\n{pd.DataFrame(results).T.to_string(na_rep='')}")
    print("\nHis fastest 15 seconds, in syllables per second:\n")
    print(fastest_songs(speed, songs).to_string(index=False))
    # `python -m stan.meaning build` makes this one, once the models have answered.
    path = PROCESSED / "passages.parquet"
    if path.exists():
        print("\nHow much faster he is in each mood than in the rest of the same song:\n")
        print(by_mood(lines, pd.read_parquet(path)).to_string())


if __name__ == "__main__":
    main()
