"""Two games with our own sentences: which verse is about something else, and which song is this?

The first one is how researchers test topic models. If a fan can't tell which of four verses comes
from another topic, that topic doesn't mean much. The models play the same rounds. Neither game has
any lyrics, so the page can also go on the site.
"""

import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from stan.crowd.build import PLAYS
from stan.jobs import load_answers, question, record, save_job
from stan.meaning.songs import pick_songs
from stan.page import draw, serve
from stan.paths import ROOT
from stan.vectors import text_id

PAGE = Path(__file__).with_name("game.html")
LABELS = ROOT / "labels" / "game.csv"
JOB = "game"
CARDS = 4  # in a round
ROUNDS = 3  # for each topic
FAMOUS = 100  # songs with the most listeners, for the second game
GUESSES = 40  # rounds of the second game

INSTRUCTIONS = {
    "odd": """\
You will get four short descriptions of verses by Eminem. Three of them are about the same kind of \
thing, and one is about something else. Say which one doesn't belong.
""",
    "song": """\
You know Eminem's music inside out. You will get a short description of one of his songs, and the \
titles of four songs. Say which song it describes.
""",
}
FORM = 'Answer with JSON only, in this form: {"card": 1}\n'


def play(songs, passages, topics):
    """Write the questions for the models and the page for the site, and let the fan play."""
    rounds = make_rounds(songs, passages, topics)
    save_job(JOB, [_ask(one) for one in rounds])
    draw(PAGE, rounds, "game")
    done = dict(zip(*(load_labels()[name] for name in ("id", "right")), strict=True))
    serve(PAGE, lambda: [one | {"saved": done.get(one["id"])} for one in rounds], save_label)


def make_rounds(songs, passages, topics):
    """The rounds of both games. For the same topics, they are always the same.

    `right` is the number of the right card. `clue` is what the other game would ask for: what the
    three verses are about, or the description of the song.
    """
    rng = random.Random(8)
    rounds = [*_find_odd_ones(passages, topics, rng), *_find_songs(songs, passages, rng)]
    return [{"id": text_id("\n".join(one["cards"])), **one} for one in rounds]


def _find_odd_ones(passages, topics, rng):
    names = topics[topics["method"] == "sentences"].set_index("topic")["name"]
    verses = passages[passages["sentences"].isin(names.index)]
    rounds = []
    for topic, name in names.items():
        inside = verses[verses["sentences"] == topic].groupby("song_id")["about"].agg(list)
        outside = verses[verses["sentences"].map(names) != name]  # two topics can share a name
        for _ in range(ROUNDS if len(inside) >= CARDS - 1 else 0):
            chosen = rng.sample(inside.index.tolist(), CARDS - 1)
            cards = [rng.choice(inside[song]) for song in chosen]
            right = rng.randrange(CARDS)
            cards.insert(
                right, rng.choice(outside["about"][~outside["song_id"].isin(chosen)].tolist())
            )
            rounds.append({"game": "odd", "clue": name, "cards": cards, "right": right})
    rng.shuffle(rounds)
    return rounds


def _find_songs(songs, passages, rng):
    known = pick_songs(songs, passages).merge(PLAYS, on="song_id")
    known = known[known["about"] != ""].nlargest(FAMOUS, "listeners")
    titles = known["title"].tolist()
    rounds = []
    for title, about in rng.sample([*zip(titles, known["about"], strict=True)], len(known)):
        if _telling(title).isdisjoint(_telling(about)) and len(titles) >= CARDS:
            cards = rng.sample([other for other in titles if other != title], CARDS - 1)
            right = rng.randrange(CARDS)
            cards.insert(right, title)
            rounds.append({"game": "song", "clue": about, "cards": cards, "right": right})
    return rounds[:GUESSES]


def _telling(text):
    """The words of a text that would give a title away."""
    return set(re.findall(r"\w{3,}", text.lower())) - ENGLISH_STOP_WORDS


def _ask(one):
    cards = "\n".join(f"{n}. {card}" for n, card in enumerate(one["cards"], 1))
    content = cards if one["game"] == "odd" else f"{one['clue']}\n\n{cards}"
    form = record({"card": {"type": "integer", "enum": [*range(1, CARDS + 1)]}})
    return question(one["id"], one["id"], INSTRUCTIONS[one["game"]] + FORM, content, form)


def score_games(songs, passages, topics):
    """How often each player was right. By luck it is a quarter of the time.

    The real share is most likely within `give or take` of that. Rounds with old topics don't count.
    """
    plays = _load_plays(make_rounds(songs, passages, topics))
    right = plays.groupby(["game", "player"], sort=False)["right"]
    table = right.agg(right="mean", rounds="size")
    return table.assign(
        **{"give or take": 1.96 * np.sqrt(table["right"] * (1 - table["right"]) / table["rounds"])}
    )


def score_each_topic(songs, passages, topics):
    """How often all players together found the odd one out for each topic, the hardest first."""
    plays = _load_plays(make_rounds(songs, passages, topics))
    odd = plays[plays["game"] == "odd"].rename(columns={"clue": "topic"})
    return odd.groupby("topic")["right"].agg(right="mean", rounds="size").sort_values("right")


def _load_plays(rounds):
    """One row for each round that someone played, and whether they were right."""
    rounds = pd.DataFrame(rounds).rename(columns={"right": "card"})
    fan = load_labels().assign(player="you")
    answers = load_answers(JOB).dropna(subset="answer").rename(columns={"model": "player"})
    answers = answers.merge(rounds[["id", "card"]])
    answers["right"] = answers["answer"].str["card"] == answers["card"] + 1
    plays = pd.concat([fan, answers])[["id", "player", "right"]]
    return plays.merge(rounds, on="id").astype({"right": bool})


def save_label(played):
    labels = load_labels()
    rows = labels[labels["id"] != played["id"]].to_dict("records")
    LABELS.parent.mkdir(exist_ok=True)
    pd.DataFrame([*rows, {name: played[name] for name in ("id", "right")}]).to_csv(
        LABELS, index=False
    )


def load_labels():
    """The rounds that the fan played, and whether each was right."""
    if not LABELS.exists():
        return pd.DataFrame(columns=["id", "right"])
    return pd.read_csv(LABELS)
