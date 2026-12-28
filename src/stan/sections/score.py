"""Compares the models' splits with what we know, and works out which songs to check by hand.

We know who performs a line if its song was labeled by hand, or if a fan wrote it in a heading.
Those lines show how often the models are wrong at each level of doubt, and so how many mistakes
to expect in the songs that nobody has checked.
"""

from itertools import chain, combinations

import pandas as pd

from stan.jobs import load_answers
from stan.sections.questions import TRIAL
from stan.sections.splits import by_line, load_labels, load_model_splits, opinions

GOAL = 0.98  # the share of lines that should name the right performers
VERSE = 16  # lines


def print_scores(sheets):
    """Print how often the models agree with the labels and each other, and what needs checking."""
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

    lines = find_doubts(sheets, labels, splits)
    levels = lines.groupby("doubt").agg(
        lines=("known", "size"), known=("known", "sum"), wrong=("wrong", "sum")
    )
    print(f"Songs with several performers: lines by doubt, and how many are wrong\n{levels}\n")
    print(f"Lines that should name the right performers by now: {1 - lines['risk'].mean():.1%}")
    print(f"Songs to check by hand to get to {GOAL:.0%}: {len(songs_needed(lines))}")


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


def find_doubts(sheets, labels, splits):
    """Every line of the songs with several performers, and the risk that its answer is wrong.

    The answer is the one from the model we trust most.
    """
    rows = []
    for id, sheet in sheets.items():
        if len(sheet["performers"]) > 1:
            answers = [by_line(split, sheet) for _, split in opinions(splits, id)[:2]]
            known = [line["named"] for line in sheet["lines"]]
            if id in labels:
                known = [section["performers"] for section in by_line(labels[id], sheet)]
            for n, performers in enumerate(known):
                given = [answer[n] for answer in answers]
                wrong = bool(performers and given) and given[0]["performers"] != performers
                rows.append((id, _doubt(given), bool(performers), wrong))
    lines = pd.DataFrame(rows, columns=["song_id", "doubt", "known", "wrong"])
    seen = lines[lines["known"]].groupby("doubt")["wrong"].agg(["sum", "size"])
    seen = seen.reindex(lines["doubt"].unique(), fill_value=0)
    # Count one wrong verse and one right one in advance, so that a little luck isn't enough.
    rates = (seen["sum"] + VERSE) / (seen["size"] + 2 * VERSE)
    rates["no answer"] = 1
    return lines.assign(risk=lines["doubt"].map(rates).where(~lines["known"], 0))


def _doubt(given):
    """How doubtful a line is, going by the sections that up to two models put it in."""
    if not given:
        return "no answer"
    if given[0]["performers"] != given[-1]["performers"]:
        return "they disagree"
    answers = "both agree" if len(given) > 1 else "one answer"
    return f"{answers}, {'sure' if all(section['sure'] for section in given) else 'not sure'}"


def songs_needed(lines):
    """The songs to check by hand until enough lines should be right, the riskiest first."""
    risks = lines.groupby("song_id")["risk"].sum().sort_values(ascending=False, kind="stable")
    before_each = risks.sum() - risks.cumsum() + risks
    return risks.index[before_each > (1 - GOAL) * len(lines)].tolist()
