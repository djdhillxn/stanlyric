"""Asks the models what each link is for, and joins what they and the fan say about it."""

import hashlib

import pandas as pd

from stan.jobs import question, record
from stan.meaning.pairs import best_answers
from stan.paths import ROOT

JOB = "quotes"
LABELS = ROOT / "labels" / "quotes.csv"
LINK = ["newer", "older", "kind"]  # what tells one link from another
AROUND = 2  # lines to show before and after a passage
PLACES = 3  # where a song says a name, to show no more than this

INSTRUCTIONS = """\
You know Eminem's music inside out. You will get some lines from one of his songs that may point \
to an older song or album of his. They share words with that song, or they have its title or the \
album's name in them. Say whether he means the older one.

- judged: "callback" if he brings back the older song or album on purpose, so that a fan who knows \
both would notice. "habit" if he just likes to say it this way. "luck" if anyone might say it, or \
if the words mean something else here.
- tone: how he speaks of the older song or album: "proud", "critical", or "neither".
- why: one sentence of 8 to 20 words that says what he does with the older one. For a habit or \
luck, say what the words mean in the newer song.

How to write the sentence:
- Use plain words of your own, and never quote the lyrics.
- Call Eminem "he", and leave out both titles.

Answer with JSON only, in this form:
{"judged": "callback", "tone": "proud", "why": "He ..."}
"""


def ask_all(links, songs, lines):
    """The question about each link that is his. Two versions of one song need no question."""
    names = _name_everything(songs)
    text = lines.set_index(["song_id", "line"])["text"].to_dict()
    questions = []
    for link in links[links["his"] & ~links["version"]].itertuples():
        newer = _show(text, link.newer, link.newer_lines)
        content = f"Newer song: {names[link.newer]}\n{newer}\n\n"
        if link.kind == "album":
            content += f"Older album, named in these lines: {names[link.older]}"
        elif link.kind == "title":
            content += f"Older song, with its title in these lines: {names[link.older]}"
        else:
            older = _show(text, link.older, link.older_lines)
            content += f"Older song: {names[link.older]}\n{older}"
        id = " + ".join([link.newer, link.older, link.kind])
        text_id = hashlib.sha256(content.encode()).hexdigest()[:8]
        questions.append(question(id, text_id, INSTRUCTIONS, content, _answer_form()))
    return questions


def _name_everything(songs):
    """Every song and album with its year."""
    albums = songs[songs["tier"] == 1].groupby("album")["year"].min()
    names = dict(
        zip(songs["song_id"], songs["title"] + " (" + songs["year"].astype(str) + ")", strict=True)
    )
    return names | {album: f"{album} ({year})" for album, year in albums.items()}


def _show(text, song, numbers):
    parts = find_parts(numbers)
    shown = ("\n".join(text[song, n] for n in part if (song, n) in text) for part in parts)
    return "\n...\n".join(shown)


def find_parts(numbers):
    """The lines to show of a passage, with those around it. Lines far apart make several parts."""
    parts = []
    for number in numbers:
        if parts and number - AROUND <= parts[-1][-1] + 1:
            parts[-1] = range(parts[-1][0], number + AROUND + 1)
        else:
            parts.append(range(number - AROUND, number + AROUND + 1))
    return parts[:PLACES]


def _answer_form():
    return record(
        {
            "judged": {"type": "string", "enum": ["callback", "habit", "luck"]},
            "tone": {"type": "string", "enum": ["proud", "critical", "neither"]},
            "why": {"type": "string"},
        }
    )


def add_answers(links, songs, lines):
    """Add what the models and the fan said about each link, and whether he means it.

    `means_it` goes by the fan, or by the models for a link that the fan hasn't seen. It is empty if
    nobody has said anything yet.
    """
    questions = ask_all(links, songs, lines)
    said = pd.DataFrame(best_answers(JOB, questions, "why"), columns=["judged", "tone", "why"])
    ids = pd.DataFrame([asked["id"].split(" + ") for asked in questions], columns=LINK)
    links = links.merge(ids.join(said), how="left", on=LINK)
    links = links.merge(load_labels(), how="left", on=LINK)
    by_fan = links["answer"].map({"known": True, "new": True, "no": False})
    by_model = links["judged"].map({"callback": True, "habit": False, "luck": False})
    return links.assign(means_it=by_fan.fillna(by_model))


def load_labels():
    """The fan's answer to each link: "known", "new" to the fan but meant, or "no"."""
    if not LABELS.exists():
        return pd.DataFrame(columns=[*LINK, "answer"])
    return pd.read_csv(LABELS)
