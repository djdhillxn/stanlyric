"""Builds the section table from the hand labels and the models' answers."""

import pandas as pd

from stan.paths import PROCESSED
from stan.sections.splits import by_line, load_labels, load_model_splits, opinions, with_named


def build_sections(sheets):
    """One row per section of each song.

    Hand labels win, then the most trusted model. Headings that name performers correct the model.
    """
    labels, splits = load_labels(sheets), load_model_splits(sheets)
    rows = []
    for id, sheet in sheets.items():
        if id in labels:
            source, split = "hand", labels[id]
        elif answers := opinions(splits, id):
            source, split = answers[0][0], with_named(answers[0][1], sheet)
        else:
            continue
        for line, section in enumerate(by_line(split, sheet), 1):
            rows.append({"song_id": id, "line": line, "source": source, **section})
    if not rows:
        raise SystemExit("There are no answers or labels to build from yet.")

    lines = pd.read_parquet(
        PROCESSED / "lines.parquet", columns=["song_id", "line", "start", "end"]
    )
    table = pd.DataFrame(rows).merge(lines, on=["song_id", "line"], validate="1:1")
    sections = table.groupby(["song_id", "first_line"], sort=False).agg(
        last_line=("line", "max"),
        type=("type", "first"),
        performers=("performers", "first"),
        start=("start", "min"),
        end=("end", "max"),
        sure=("sure", "first"),
        source=("source", "first"),
    )
    sections = sections.reset_index()
    sections.insert(1, "section", sections.groupby("song_id").cumcount() + 1)
    return sections
