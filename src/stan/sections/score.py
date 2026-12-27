"""Compares the models' splits with the ones made by hand, and with each other."""

from itertools import chain, combinations

import pandas as pd

from stan.jobs import load_answers
from stan.sections.questions import TRIAL
from stan.sections.splits import by_line, load_labels, load_model_splits


def print_scores(sheets):
    """Print how many questions each model answered, and how often it agrees with the others."""
    answers = load_answers("sections")
    if answers.empty:
        print("No answers yet. Put the files from Colab in data/answers/.")
        return
    results = answers["problem"].fillna("answered")
    print(pd.crosstab(answers["model"], results).to_string(), end="\n\n")

    labels, splits = load_labels(sheets), load_model_splits(sheets)
    groups = {"All": list(chain(*TRIAL.values())), **TRIAL}
    against_labels = {
        (model, group): _agreement(split, labels, sheets, ids)
        for model, split in splits.items()
        for group, ids in groups.items()
    }
    if not labels:
        print("No songs are labeled by hand yet, so there is no telling who is right.\n")
    _print_shares("Agreement with the labels made by hand", against_labels)
    against_each_other = {
        (one, other): _agreement(splits[one], splits[other], sheets, sheets)
        for one, other in combinations(splits, 2)
    }
    _print_shares("Agreement between the models", against_each_other)


def _agreement(splits, others, sheets, ids):
    """The share of lines, and of section starts, on which two sets of splits agree."""
    shared = [id for id in ids if id in splits and id in others]
    if not shared:
        return None
    rows = chain(*[compare(splits[id], others[id], sheets[id]) for id in shared])
    shares = pd.DataFrame(rows).groupby(0, sort=False)[1].mean()
    return {"songs": len(shared), **shares}


def compare(split, other, sheet):
    """Whether two splits of a song agree, as (measure, agrees) pairs for its lines and starts."""
    pairs = []
    # A start counts as shared if the other split has one within a line of it.
    mine, theirs = [{s["first_line"] for s in x[1:]} for x in (split, other)]
    for some, rest in ((mine, theirs), (theirs, mine)):
        pairs += [("section starts", bool(rest & {n - 1, n, n + 1})) for n in some]
    for a, b in zip(by_line(split, sheet), by_line(other, sheet), strict=True):
        pairs.append(("type", a["type"] == b["type"]))
        if len(sheet["performers"]) > 1:
            same = a["performers"] == b["performers"]
            eminem = ("Eminem" in a["performers"]) == ("Eminem" in b["performers"])
            pairs += [("Eminem or not", eminem), ("performers", same)]
            if a["sure"] and b["sure"]:
                pairs.append(("performers when sure", same))
    return pairs


def _print_shares(title, rows):
    rows = {name: row for name, row in rows.items() if row}
    if rows:
        table = pd.DataFrame(rows).T
        shares = table.drop(columns="songs").map(lambda x: "" if pd.isna(x) else f"{x:.0%}")
        shares.insert(0, "songs", table["songs"].astype(int))
        print(f"{title}\n{shares.to_string()}\n")
