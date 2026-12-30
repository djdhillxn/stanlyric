"""Builds the table of sections from the models' answers, and shows how far to trust it."""

from itertools import combinations

import pandas as pd

from stan.paths import PROCESSED
from stan.sections.splits import by_line, with_named


def build_sections(sheets, splits):
    """One row per section of each song, from the most trusted model that split it.

    Headings that name the performers correct the model.
    """
    rows = []
    for id, sheet in sheets.items():
        model = next((model for model in splits if id in splits[model]), None)
        if model:
            split = with_named(splits[model][id], sheet)
            for line, section in enumerate(by_line(split, sheet), 1):
                rows.append({"song_id": id, "line": line, "source": model, **section})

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


def score_sections(sheets, splits):
    """In songs with several performers: how many lines the models give to the right ones.

    Some lyrics print who performs a part. The models don't get to see those names, so they show how
    often each model is right. Everywhere else, the two models can only be held against each other.
    """
    several = {id: sheet for id, sheet in sheets.items() if len(sheet["performers"]) > 1}
    printed = {id: [line["named"] for line in sheet["lines"]] for id, sheet in several.items()}
    given = {
        model: {
            id: [section["performers"] for section in by_line(split, several[id])]
            for id, split in by_song.items()
            if id in several
        }
        for model, by_song in splits.items()
    }
    rows = {f"{model} against printed names": _compare(given[model], printed) for model in given}
    for one, other in combinations(given, 2):
        rows[f"{one} against {other}"] = _compare(given[one], given[other])
    return pd.DataFrame(rows).T


def _compare(ones, others):
    """How often two sources name the same performers, and agree on whether it is Eminem."""
    pairs = [
        (id, one, other)
        for id in ones.keys() & others.keys()
        for one, other in zip(ones[id], others[id], strict=True)
        if other
    ]
    same = [sorted(one) == sorted(other) for _, one, other in pairs]
    him = [("Eminem" in one) == ("Eminem" in other) for _, one, other in pairs]
    return {
        "songs": len({id for id, *_ in pairs}),
        "lines": len(pairs),
        "same performers": sum(same) / max(len(pairs), 1),
        "Eminem or not": sum(him) / max(len(pairs), 1),
    }
