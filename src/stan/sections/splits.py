"""Songs split into sections: what the models said, what was labeled by hand, and how they differ.

A split is a list of sections in order. Each one runs until the next one starts, so together they
cover the whole song.
"""

import pandas as pd

from stan.corpus.lines import trace_lines
from stan.jobs import load_answers
from stan.paths import ROOT
from stan.sections.sheets import SOMEONE_ELSE, keep_text, kept_text

LABELS = ROOT / "labels" / "sections.csv"
COLUMNS = ["song_id", "text_id", "first_line", "type", "performers"]

# The models in the order we trust them.
MODELS = ["Gemma 4 31B", "Qwen3.8 27B", "Mistral Small 4"]


def tidy(sections, sheet):
    """Put sections in order, start them at line 1, and join neighbors that say the same."""
    # A label can name someone that the credits no longer list.
    labeled = [name for section in sections for name in section["performers"]]
    names = list(dict.fromkeys([*sheet["performers"], *labeled, SOMEONE_ELSE]))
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


def fit(sections, text_id, sheet):
    """The split of a song whose sections were made from the text with this ID.

    If the lyrics have been corrected since, the sections move with their lines. If they have
    changed too much for that, the answer is None.
    """
    if text_id != sheet["text_id"]:
        older = kept_text(text_id)
        was = older and trace_lines([line["text"] for line in sheet["lines"]], older)
        if not was:
            return None
        sections = [
            section | {"first_line": sum(n < section["first_line"] for n in was) + 1}
            for section in sections
        ]
    return tidy(sections, sheet)


def load_model_splits(sheets):
    """Each model's split of each song it answered for: {model: {song_id: split}}."""
    splits = {}
    for row in load_answers("sections").dropna(subset="answer").itertuples():
        if split := fit(row.answer["sections"], row.text_id, sheets[row.id]):
            splits.setdefault(row.model, {})[row.id] = split
    return splits


def opinions(splits, song_id):
    """The models that answered for a song, with their splits, the most trusted first."""
    return [(model, splits[model][song_id]) for model in MODELS if song_id in splits.get(model, {})]


def load_labels(sheets):
    """The splits made by hand, by song ID. Those that no longer fit the lyrics are left out."""
    labels = {}
    for (song_id, text_id), rows in _label_file().groupby(["song_id", "text_id"]):
        if song_id in sheets:
            rows = rows.assign(performers=rows["performers"].str.split("; "), sure=True)
            sections = rows[["first_line", "type", "performers", "sure"]].to_dict("records")
            if split := fit(sections, text_id, sheets[song_id]):
                labels[song_id] = split
    return labels


def save_label(sheet, sections):
    """Write one song's split to the label file, in place of any it had."""
    rows = pd.DataFrame(tidy(sections, sheet))
    rows["performers"] = rows["performers"].str.join("; ")
    rows = rows.assign(song_id=sheet["song_id"], text_id=sheet["text_id"])[COLUMNS]
    before = _label_file()
    kept = before[before["song_id"] != sheet["song_id"]]
    keep_text(sheet)
    LABELS.parent.mkdir(exist_ok=True)
    pd.concat([kept, rows]).sort_values(["song_id", "first_line"]).to_csv(LABELS, index=False)


def _label_file():
    if not LABELS.exists():
        return pd.DataFrame(columns=COLUMNS)
    # Some text IDs look like numbers, so say that they aren't.
    return pd.read_csv(LABELS, dtype={"text_id": str})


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
