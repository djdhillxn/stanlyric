"""Songs split into sections: what the models said, what was labeled by hand, and how they differ.

A split is a list of sections in order. Each one runs until the next one starts, so together they
cover the whole song.
"""

import pandas as pd

from stan.jobs import load_answers
from stan.paths import ROOT
from stan.sections.sheets import SOMEONE_ELSE

LABELS = ROOT / "labels" / "sections.csv"
COLUMNS = ["song_id", "text_id", "first_line", "type", "performers"]

# The models in the order we trust them.
MODELS = ["Gemma 4 31B", "Qwen3.8 27B", "Mistral Small 4"]


def tidy(sections, sheet):
    """Put sections in order, start them at line 1, and join neighbors that say the same."""
    names = [*sheet["performers"], SOMEONE_ELSE]
    # Where two start on the same line, the first one is empty, so the last one counts.
    by_start = {s["first_line"]: s for s in sorted(sections, key=lambda s: s["first_line"])}
    split = []
    for section in by_start.values():
        performers = sorted(set(section["performers"]), key=names.index)
        if split and (split[-1]["type"], split[-1]["performers"]) == (section["type"], performers):
            split[-1]["sure"] &= section["sure"]
        else:
            split.append(section | {"performers": performers})
    split[0]["first_line"] = 1
    return split


def load_model_splits(sheets):
    """Each model's split of each song it answered for: {model: {song_id: split}}."""
    splits = {}
    for row in load_answers("sections").dropna(subset="answer").itertuples():
        split = tidy(row.answer["sections"], sheets[row.id])
        splits.setdefault(row.model, {})[row.id] = split
    return splits


def opinions(splits, song_id):
    """The models that answered for a song, with their splits, the most trusted first."""
    return [(model, splits[model][song_id]) for model in MODELS if song_id in splits.get(model, {})]


def load_labels(sheets):
    """The splits made by hand, by song ID. Songs whose lyrics have changed since are left out."""
    labels = {}
    for (song_id, text_id), rows in _label_file().groupby(["song_id", "text_id"]):
        if song_id in sheets and sheets[song_id]["text_id"] == text_id:
            rows = rows.assign(performers=rows["performers"].str.split("; "), sure=True)
            sections = rows[["first_line", "type", "performers", "sure"]].to_dict("records")
            labels[song_id] = tidy(sections, sheets[song_id])
    return labels


def save_label(sheet, sections):
    """Write one song's split to the label file, in place of any it had."""
    rows = pd.DataFrame(tidy(sections, sheet))
    rows["performers"] = rows["performers"].str.join("; ")
    rows = rows.assign(song_id=sheet["song_id"], text_id=sheet["text_id"])[COLUMNS]
    before = _label_file()
    kept = before[before["song_id"] != sheet["song_id"]]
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
