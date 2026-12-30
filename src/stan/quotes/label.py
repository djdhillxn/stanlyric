"""A page on this computer where a fan says which links he means, given both passages."""

from pathlib import Path

import pandas as pd

from stan.page import serve
from stan.paths import PROCESSED
from stan.quotes.ask import LABELS, LINK, find_parts, load_labels
from stan.quotes.links import to_letters

PAGE = Path(__file__).with_name("label.html")


def label(links, songs):
    """Open the page in the browser, and save each answer as it comes in."""
    serve(PAGE, lambda: choose_links(links, songs), save_label)


def choose_links(links, songs):
    """What the page shows of each link that is his: the quotes first, the strongest at the top."""
    links = links[links["his"] & ~links["version"]]
    words = pd.read_parquet(
        PROCESSED / "words.parquet", columns=["song_id", "line", "text", "spelling"]
    )
    words = words[words["song_id"].isin({*links["newer"], *links["older"]})]
    said = {
        place: list(zip(line["text"], line["spelling"].map(to_letters), strict=True))
        for place, line in words.groupby(["song_id", "line"])
    }
    names = songs.set_index("song_id")["title"]
    return [
        {name: getattr(link, name) for name in LINK}
        | {
            "names": [names[link.newer], names.get(link.older, link.older)],
            "passages": [
                _show(said, link.newer, link.newer_lines, set(link.words)),
                _show(said, link.older, link.older_lines, set(link.words)),
            ],
            "answer": None if pd.isna(link.answer) else link.answer,
        }
        for link in links.itertuples()
    ]


def _show(said, song, numbers, shared):
    """The parts of a passage as lines, and the lines as words with a mark on the shared ones."""
    return [
        [
            [[text, n in numbers and not shared.isdisjoint(form)] for text, form in said[song, n]]
            for n in part
            if (song, n) in said
        ]
        for part in find_parts(numbers)
    ]


def save_label(link):
    """Add an answer to the labels, or replace the one that the link had."""
    labels = load_labels()
    same = (labels[LINK] == [link[name] for name in LINK]).all(axis=1)
    rows = labels[~same].to_dict("records") + [{name: link[name] for name in [*LINK, "answer"]}]
    LABELS.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).sort_values(LINK).to_csv(LABELS, index=False)
