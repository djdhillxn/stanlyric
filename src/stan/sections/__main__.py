"""Splits every song into sections, and says who performs each one. The steps, in order:

ask    write the questions that notebooks/run_models.ipynb puts to the models on Google Colab
label  split the trial songs by hand, in the browser
score  see how often the models are right, and how many songs are left to check
check  correct the songs that are most likely wrong, until 98% of lines should be right
build  save every song's sections to data/processed
"""

import argparse
from itertools import chain

from stan.jobs import save_job
from stan.paths import PROCESSED, ROOT
from stan.sections.build import build_sections
from stan.sections.label import label, songs_to_check, trial_songs
from stan.sections.questions import TRIAL, ask
from stan.sections.score import print_scores
from stan.sections.sheets import keep_text, load_sheets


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
        for sheet in sheets.values():
            keep_text(sheet)
        trial = set(chain(*TRIAL.values()))
        path = save_job("sections", [ask(sheet, id in trial) for id, sheet in sheets.items()])
        print(f"{path.relative_to(ROOT)}: {len(sheets)} questions, {len(trial)} in the trial")
    elif step == "label":
        label(trial_songs, sheets)
    elif step == "score":
        print_scores(sheets)
    elif step == "check":
        label(songs_to_check, sheets)
    elif step == "build":
        sections = build_sections(sheets)
        sections.to_parquet(PROCESSED / "sections.parquet", index=False)
        songs = sections["song_id"].nunique()
        print(f"sections: {len(sections):,} rows, for {songs} of {len(sheets)} songs")


if __name__ == "__main__":
    main()
