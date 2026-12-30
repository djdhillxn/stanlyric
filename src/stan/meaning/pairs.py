"""Finds pairs of his songs that are about the same thing in different words, and checks them.

The models say what the two songs share. Whether that rings true is for a fan to say, in a quiz
that mixes the pairs with random ones, to see how alike any two of his songs seem.
"""

import hashlib
import random
from itertools import combinations

import numpy as np
import pandas as pd

from stan.jobs import MODELS, load_answers, question, record, save_job
from stan.meaning.describe import long_runs
from stan.meaning.passages import load_lyrics
from stan.meaning.songs import pick_songs, shared_words, song_vectors
from stan.paths import ROOT

JOB = "pairs"
LABELS = ROOT / "labels" / "pairs.csv"
NEAR = 5  # each song is among this many closest to the other by meaning
FAR = 0.1  # and not among this share of the closest by shared words
QUIZ = 30  # pairs, and as many random ones

INSTRUCTIONS = """\
You know Eminem's music inside out. You will get short descriptions of two of his songs, one \
sentence for the whole song and then one for each part. The two may have something in common that \
few people have noticed.

- shared: one sentence of 10 to 25 words that says what the two have in common. Be concrete: name \
the situation, the feeling or the person, and leave out what is true of most of his songs.
- close: true if a fan would agree that the two belong together, and false if it is a stretch.

Use plain words, call Eminem "he", and start with "Both" or "In both".

Answer with JSON only, in this form:
{"shared": "Both ...", "close": true}
"""


def find_pairs(songs, passages):
    """Pairs of his songs that are close by meaning but not by words, the closest first.

    `meaning` and `words` say how close: 1 if each is the other's closest song.
    """
    ids = np.array(pick_songs(songs, passages)["song_id"])
    vectors = song_vectors(ids, passages)
    meaning, words = _places(vectors @ vectors.T), _places(shared_words(ids))
    pairs = pd.DataFrame(combinations(range(len(ids)), 2), columns=["one", "other"])
    one, other = pairs["one"], pairs["other"]
    pairs["meaning"] = np.maximum(meaning[one, other], meaning[other, one])
    pairs["words"] = np.minimum(words[one, other], words[other, one])
    pairs = pairs[(pairs["meaning"] <= NEAR) & (pairs["words"] > FAR * len(ids))]
    pairs = pairs.assign(one=ids[pairs["one"]], other=ids[pairs["other"]])
    return pairs.sort_values(["meaning", "words"], ascending=[True, False], ignore_index=True)


def _places(closeness):
    """The place of each song in the list of the closest songs to each song."""
    others = closeness.copy()
    np.fill_diagonal(others, np.inf)
    return np.argsort(np.argsort(-others, axis=1, kind="stable"), axis=1)


def add_answers(pairs, passages):
    """Ask the models what the songs of each pair share, and add what they and the fan said.

    `shared` and `close` are from the most trusted model whose sentence doesn't quote the lyrics.
    """
    said = passages.dropna(subset="about").groupby("song_id")["about"].agg("\n".join)
    ids = pairs["one"] + " + " + pairs["other"]
    questions = [
        _ask(id, said[one], said[other])
        for id, one, other in zip(ids, pairs["one"], pairs["other"], strict=True)
    ]
    save_job(JOB, questions)
    found = pd.DataFrame(best_answers(JOB, questions, "shared"), columns=["shared", "close"])
    return pairs.join(found).merge(load_labels(), how="left", on=["one", "other"])


def best_answers(job, questions, sentence):
    """An answer to each question about some songs, or an empty one if there is none yet.

    It is from the most trusted model whose sentence doesn't quote those songs. The ID of a question
    has the IDs of its songs, with " + " in between.
    """
    current = {(asked["id"], asked["text_id"]) for asked in questions}
    answers = load_answers(job).dropna(subset="answer")
    answers = answers.sort_values("model", key=lambda names: names.map(MODELS.index), kind="stable")
    lyrics = load_lyrics()
    best = {}
    for given in answers.itertuples():
        said = long_runs(given.answer[sentence])
        quoted = [said & long_runs(lyrics.get(song, "")) for song in given.id.split(" + ")]
        if (given.id, given.text_id) in current and not any(quoted):
            best.setdefault(given.id, given.answer)
    return [best.get(asked["id"], {}) for asked in questions]


def _ask(id, one, other):
    content = f"Song A\n{one}\n\nSong B\n{other}"
    text_id = hashlib.sha256(content.encode()).hexdigest()[:8]
    form = record({"shared": {"type": "string"}, "close": {"type": "boolean"}})
    return question(id, text_id, INSTRUCTIONS, content, form)


def score_quiz(pairs):
    """How many pairs ring true so far: random ones, and the found ones by what the model says."""
    labels = load_labels().merge(pairs[["one", "other", "meaning", "close"]], how="left")
    kinds = labels["close"].map({True: "found, close", False: "found, a stretch"}).fillna("found")
    kinds = kinds.where(labels["meaning"].notna(), "random")
    return labels.groupby(kinds)["alike"].agg(rings_true="sum", pairs="size")


def load_labels():
    """What the fan said in the quiz so far: whether the songs of a pair are alike."""
    if not LABELS.exists():
        return pd.DataFrame(columns=["one", "other", "alike"])
    return pd.read_csv(LABELS)


def quiz(pairs, songs, passages):
    """Show the closest pairs and random ones in a random order, and save each answer."""
    songs = pick_songs(songs, passages)
    title = songs.set_index("song_id")["title"]
    rng = random.Random(8)
    shown = list(zip(pairs["one"][:QUIZ], pairs["other"][:QUIZ], strict=True))
    found = set(zip(pairs["one"], pairs["other"], strict=True))
    others = [pair for pair in combinations(songs["song_id"], 2) if pair not in found]
    shown += rng.sample(others, len(shown))
    rng.shuffle(shown)
    labels = load_labels()
    done = set(zip(labels["one"], labels["other"], strict=True))
    todo = [pair for pair in shown if pair not in done]
    print("Are the two about the same kind of thing? Type y or n, Enter to skip, or q to stop.\n")
    for number, (one, other) in enumerate(todo, 1):
        reply = input(f"{number} of {len(todo)}: {title[one]} + {title[other]}? ").strip().lower()
        if reply == "q":
            break
        if reply in ("y", "n"):
            labels.loc[len(labels)] = [one, other, reply == "y"]
            LABELS.parent.mkdir(exist_ok=True)
            labels.to_csv(LABELS, index=False)
