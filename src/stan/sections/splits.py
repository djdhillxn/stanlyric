"""Songs split into sections, as the models did it.

A split is a list of sections in order. Each one runs until the next one starts, so together they
cover the whole song.
"""

from stan.jobs import load_answers
from stan.sections.questions import ask
from stan.sections.sheets import SOMEONE_ELSE


def load_splits(sheets):
    """Each model's split of each song, the most trusted model first: {model: {song_id: split}}."""
    splits = {}
    for row in load_answers([ask(sheet) for sheet in sheets.values()]).itertuples():
        splits.setdefault(row.model, {})[row.id] = tidy(row.answer["sections"], sheets[row.id])
    return splits


def tidy(sections, sheet):
    """Put sections in order, start them at line 1, and join neighbors that say the same."""
    # An answer can name someone that the credits no longer list.
    given = [name for section in sections for name in section["performers"]]
    names = list(dict.fromkeys([*sheet["performers"], *given, SOMEONE_ELSE]))
    # Where two start on the same line, the first one is empty, so the last one counts.
    by_start = {s["first_line"]: s for s in sorted(sections, key=lambda s: s["first_line"])}
    split = []
    for first_line, section in by_start.items():
        if split and first_line > len(sheet["lines"]):
            break
        performers = sorted(set(section["performers"]), key=names.index)
        if split and (split[-1]["type"], split[-1]["performers"]) == (section["type"], performers):
            split[-1]["sure"] &= section["sure"]
        else:
            split.append(section | {"performers": performers})
    split[0]["first_line"] = 1
    return split


def by_line(split, sheet):
    """The section that each line of the song is in."""
    ends = [section["first_line"] for section in split[1:]] + [len(sheet["lines"]) + 1]
    pairs = zip(split, ends, strict=True)
    return [section for section, end in pairs for _ in range(section["first_line"], end)]


def with_named(split, sheet):
    """The split with the performers that headings name, in place of those a model named."""
    sections = []
    for section, line in zip(by_line(split, sheet), sheet["lines"], strict=True):
        given = {"performers": line["named"], "sure": True} if line["named"] else {}
        sections.append(section | {"first_line": line["line"]} | given)
    return tidy(sections, sheet)
