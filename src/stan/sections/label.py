"""A page on this computer for splitting songs into sections by hand, or checking the models."""

import re
from collections import Counter
from itertools import chain, groupby
from pathlib import Path

from stan.page import serve
from stan.sections.questions import TRIAL, TYPES
from stan.sections.score import find_doubts, songs_needed
from stan.sections.sheets import SOMEONE_ELSE
from stan.sections.splits import (
    load_labels,
    load_model_splits,
    opinions,
    save_label,
    tidy,
    with_named,
)

PAGE = Path(__file__).with_name("label.html")


def trial_songs(sheets):
    """The trial songs. They start from a rough split, so that no model sways the labels."""
    labels = load_labels(sheets)
    return [_entry(sheets[id], labels, _rough_split(sheets[id])) for id in chain(*TRIAL.values())]


def songs_to_check(sheets):
    """The songs to check until enough lines are right, the riskiest first.

    Songs that are already labeled come last.
    """
    labels, splits = load_labels(sheets), load_model_splits(sheets)
    needed = songs_needed(find_doubts(sheets, labels, splits))
    entries = []
    for id in needed + [id for id in labels if len(sheets[id]["performers"]) > 1]:
        answers = opinions(splits, id)
        start = answers[0][1] if answers else _rough_split(sheets[id])
        other = {"model": answers[1][0], "sections": answers[1][1]} if answers[1:] else None
        entries.append(_entry(sheets[id], labels, start, other))
    return entries


def _entry(sheet, labels, start, other=None):
    label = labels.get(sheet["song_id"])
    names = [*sheet["performers"], SOMEONE_ELSE]
    return sheet | {
        "names": names,
        "sections": label or with_named(start, sheet),
        "saved": label is not None,
        "other": other,
    }


def _rough_split(sheet):
    """Stanzas that come back are hooks, and everything else is a verse."""
    lines = sheet["lines"]
    words = [re.sub(r"\(.*?\)|[^a-z0-9 ]", "", line["text"].lower()).strip() for line in lines]
    seen = Counter(words)
    performers = sheet["performers"] if len(sheet["performers"]) == 1 else []
    sections = []
    for _, stanza in groupby(lines, key=lambda line: line["stanza"]):
        numbers = [line["line"] for line in stanza]
        repeated = sum(seen[words[n - 1]] > 1 for n in numbers) / len(numbers)
        type = "hook" if repeated > 0.5 else "verse"
        section = {"first_line": numbers[0], "type": type, "performers": performers, "sure": True}
        sections.append(section)
    return tidy(sections, sheet)


def label(load_songs, sheets):
    """Open the page in the browser, and save each song's sections as they come in."""
    serve(
        PAGE,
        load=lambda: {"types": TYPES, "songs": load_songs(sheets)},
        save=lambda song: save_label(sheets[song["song_id"]], song["sections"]),
    )
