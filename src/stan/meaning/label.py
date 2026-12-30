"""A page on this computer where a fan goes over some of his verses by hand.

First the fan says what a verse is mainly about. Only then does the page show what the models said
about it, without their names, and the fan marks what is wrong. That tests the descriptions, and
shows which topics come closest to how a person sorts the verses.
"""

from pathlib import Path

import pandas as pd

from stan.meaning.describe import read_descriptions
from stan.page import serve
from stan.paths import ROOT
from stan.vectors import text_id

PAGE = Path(__file__).with_name("label.html")
LABELS = ROOT / "labels" / "passages.csv"
PLACE = ["song_id", "first_line", "last_line"]
PARTS = ["about", "theme", "mood", "story", "people"]
COUNT = 100


def label(songs, passages):
    """Open the page in the browser, and save each verse as it comes in."""
    serve(PAGE, lambda: choose_verses(songs, passages), save_label)


def choose_verses(songs, passages):
    """Verses of his with what the models said, and with what the fan said so far.

    The order is random, but it stays the same when songs are added.
    """
    passages = passages[passages["passage"] > 0]
    his = passages[passages["his"] & passages["about"].notna()]
    his = his.assign(first_line=his["lines"].str[0], last_line=his["lines"].str[-1])
    order = (his["song_id"] + " " + his["first_line"].astype(str)).map(text_id).sort_values()
    chosen = his.loc[order.index[:COUNT]]

    said = read_descriptions(songs, passages)
    said = said[~said["quotes"]].groupby(["song_id", "passage"])
    titles = songs.set_index("song_id")["title"]
    labels = load_labels().groupby(PLACE)
    verses = []
    for verse in chosen.itertuples():
        place = verse.song_id, int(verse.first_line), int(verse.last_line)
        saved = labels.get_group(place) if place in labels.groups else None
        wrong = {} if saved is None else dict(zip(saved["about"], saved["wrong"], strict=True))
        descriptions = said.get_group((verse.song_id, verse.passage))[["model", *PARTS]]
        verses.append(
            dict(zip(PLACE, place, strict=True))
            | {
                "title": titles[verse.song_id],
                "text": verse.text,
                "theme": "" if saved is None else saved["theme"].iloc[0],
                "saved": saved is not None,
                # In a random order, so that nothing gives the model away.
                "descriptions": [
                    description | {"wrong": wrong.get(description["about"], "").split()}
                    for description in sorted(
                        descriptions.to_dict("records"), key=lambda said: text_id(said["about"])
                    )
                ],
            }
        )
    return verses


def save_label(verse):
    """Add a verse to the labels, or replace what they said about it."""
    labels = load_labels()
    same = (labels[PLACE] == [verse[name] for name in PLACE]).all(axis=1)
    rows = [
        {name: verse[name] for name in [*PLACE, "theme"]}
        | {"model": said["model"], "about": said["about"], "wrong": " ".join(said["wrong"])}
        for said in verse["descriptions"]
    ]
    table = pd.DataFrame(labels[~same].to_dict("records") + rows)
    LABELS.parent.mkdir(exist_ok=True)
    table.sort_values([*PLACE, "model"]).to_csv(LABELS, index=False)


def load_labels():
    """One row for each description that the fan judged. `wrong` lists the parts that are wrong."""
    if not LABELS.exists():
        return pd.DataFrame(columns=[*PLACE, "theme", "model", "about", "wrong"])
    return pd.read_csv(LABELS, keep_default_na=False)
