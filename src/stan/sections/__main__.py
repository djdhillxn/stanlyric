"""Splits every song into sections, and says who performs each one. The steps, in order:

ask    write the questions that notebooks/run_models.ipynb puts to a model on Google Colab
label  split the trial songs by hand, in the browser
score  compare the models' answers with those labels, and with each other
check  go through the songs with several performers, and correct what the models got wrong
build  save every song's sections to data/processed
"""

import argparse
from itertools import chain

from stan.jobs import save_job
from stan.paths import PROCESSED, ROOT
from stan.sections.build import build_sections
from stan.sections.label import serve, songs_to_check, trial_songs
from stan.sections.questions import TRIAL, ask
from stan.sections.score import print_scores
from stan.sections.sheets import load_sheets


def main():
    parser = argparse.ArgumentParser(
        prog="python -m stan.sections",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("step", choices=["ask", "label", "score", "check", "build"])
    step = parser.parse_args().step

    sheets = load_sheets()
    if step == "ask":
        trial = set(chain(*TRIAL.values()))
        path = save_job("sections", [ask(sheet, id in trial) for id, sheet in sheets.items()])
        print(f"{path.relative_to(ROOT)}: {len(sheets)} questions, {len(trial)} in the trial")
    elif step == "label":
        serve(trial_songs, sheets)
    elif step == "score":
        print_scores(sheets)
    elif step == "check":
        serve(songs_to_check, sheets)
    elif step == "build":
        sections = build_sections(sheets)
        sections.to_parquet(PROCESSED / "sections.parquet", index=False)
        songs = sections["song_id"].nunique()
        print(f"sections: {len(sections):,} rows, for {songs} of {len(sheets)} songs")


if __name__ == "__main__":
    main()
