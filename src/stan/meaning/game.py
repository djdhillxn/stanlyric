"""Two games with our own sentences: which verse is about something else, and which song is this?

The first one is how researchers test topic models. If nobody can tell which of four verses comes
from another topic, that topic doesn't mean much. The models play it for each of our three methods.
Neither game has any lyrics, so visitors of the site can play too.
"""

import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from stan.crowd.build import PLAYS
from stan.jobs import load_answers, question, record
from stan.meaning.songs import pick_songs
from stan.meaning.topics import METHODS
from stan.page import draw
from stan.vectors import text_id

PAGE = Path(__file__).with_name("game.html")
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


def make_rounds(songs, passages, topics):
    """The rounds of both games, one per row.

    `right` is the number of the right card. `clue` is what the other game would ask for: what the
    three verses are about, or the description of the song. `method` is how the topic was found.
    """
    rng = random.Random(8)
    rounds = [one for method in METHODS for one in _find_odd_ones(passages, topics, method, rng)]
    rounds = pd.DataFrame(rounds + _find_songs(songs, passages, rng))
    return rounds.assign(id=rounds["cards"].map("\n".join).map(text_id)).drop_duplicates("id")


def _find_odd_ones(passages, topics, method, rng):
    names = topics[topics["method"] == method].set_index("topic")["name"]
    verses = passages[passages[method].isin(names.index)]
    rounds = []
    for topic, name in names.items():
        inside = verses[verses[method] == topic].groupby("song_id")["about"].agg(list)
        outside = verses[verses[method].map(names) != name]  # two topics can share a name
        for _ in range(ROUNDS if len(inside) >= CARDS - 1 else 0):
            chosen = rng.sample(inside.index.tolist(), CARDS - 1)
            cards = [rng.choice(inside[song]) for song in chosen]
            odd = rng.choice(outside["about"][~outside["song_id"].isin(chosen)].tolist())
            right = rng.randrange(CARDS)
            cards.insert(right, odd)
            row = {"game": "odd", "method": method, "clue": name, "cards": cards, "right": right}
            rounds.append(row)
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


def ask_all(rounds):
    """The question for each round."""
    form = record({"card": {"type": "integer", "enum": [*range(1, CARDS + 1)]}})
    questions = []
    for one in rounds.itertuples():
        cards = "\n".join(f"{n}. {card}" for n, card in enumerate(one.cards, 1))
        content = cards if one.game == "odd" else f"{one.clue}\n\n{cards}"
        questions.append(question(one.id, one.id, INSTRUCTIONS[one.game] + FORM, content, form))
    return questions


def score_games(rounds):
    """How often each model was right. By luck it is a quarter of the time.

    The real share is most likely within `give or take` of that.
    """
    right = _load_plays(rounds).groupby(["game", "model"], sort=False)["right"]
    table = right.agg(rounds="size", right="mean")
    spread = 1.96 * np.sqrt(table["right"] * (1 - table["right"]) / table["rounds"])
    return table.assign(**{"give or take": spread})


def score_topics_by_game(rounds):
    """How often the models found the odd one out for each topic from the sentences, best first."""
    plays = _load_plays(rounds[rounds["method"] == "sentences"]).rename(columns={"clue": "topic"})
    table = plays.groupby("topic")["right"].agg(rounds="size", right="mean")
    return table.sort_values("right", ascending=False)


def _load_plays(rounds):
    """One row for each round that a model played, and whether it was right."""
    plays = load_answers(ask_all(rounds)).merge(rounds, on="id")
    game = ("odd one out, topics by " + plays["method"]).fillna("which song is this")
    return plays.assign(game=game, right=plays["answer"].str["card"] == plays["right"] + 1)


def draw_game(rounds):
    """Save the page for visitors as data/export/game.html."""
    shown = rounds[rounds["method"].isna() | (rounds["method"] == "sentences")]
    columns = ["game", "clue", "cards", "right"]
    rows = shown[columns].assign(cards=shown["cards"].map(list)).to_dict("records")
    draw(PAGE, rows, "game")
