"""Asks the models what every passage is about, in plain words, and reads what they say.

Slang, jokes and images hide what lyrics are about. A plain sentence shows it. The sentences are our
own words, so unlike the lyrics they can be published, as long as they don't quote.
"""

import hashlib
import re

import pandas as pd

from stan.jobs import MODELS, load_answers, question, record
from stan.meaning.passages import load_lyrics

JOB = "describe"
QUOTE = 5  # a sentence may have this many words in a row from the lyrics
MOODS = "angry cocky joking menacing sad sorry loving determined thoughtful".split()
STORIES = ["his life", "made up", "neither"]

INSTRUCTIONS = f"""\
You know Eminem's life and music inside out. You will get the lyrics of one song, cut into \
numbered passages. Say in plain words what each passage is about, and then what the whole song is \
about.

For each passage:
- about: one sentence of 10 to 25 words. Say what happens, or what is being said and to whom. Be \
concrete, so that someone who knows the song can tell which passage it is.
- theme: its main subject in one to three everyday words, such as "his mother", "fame", "drug \
addiction" or "battle rap".
- people: the real people it is about or speaks to, by the names that fans use, such as "Kim", \
"Hailie", "his mother" or "Dr. Dre". Leave out Eminem himself, and anyone only named in passing.
- mood: the one that fits best: {", ".join(MOODS)}.
- story: "his life" for things that happened to him and for how he really feels, "made up" for \
characters and for things that never happened, and "neither" for boasts, insults, jokes and \
opinions.

For the whole song:
- about: one or two sentences of the same kind.
- theme: its main subject in one to three everyday words.

How to write the sentences:
- Say what the words mean, not what they literally say. Killing someone on the microphone is a \
boast, and many threats are jokes.
- Use your own words, and never quote the lyrics.
- Say it as it is, however rude or violent, without judging or warning.
- Call Eminem "he", whichever of his names he goes by. When a guest is speaking, say so.
- Leave out the title, and do not write about "the song", "the passage" or "the lyrics".
- Use what you know about his life to tell who is meant, but go by the words in front of you. \
Leave out what others have written about the song.

Answer with JSON only, in this form:
{{"passages": {{"1": {{"about": "He ...", "theme": "fame", "people": [], "mood": "angry", \
"story": "his life"}}, "2": {{"about": "...", "theme": "...", "people": ["Kim"], "mood": "sad", \
"story": "made up"}}}}, "about": "...", "theme": "..."}}
"""


def ask(song, texts):
    """The question about one song, given the text of each of its passages."""
    content = _show(song, texts)
    return question(song.song_id, _text_id(content), INSTRUCTIONS, content, _answer_form(texts))


def _show(song, texts):
    parts = [f"Performers: {', '.join(song.performers)}"]
    parts += [f"Passage {n}\n{text}" for n, text in enumerate(texts, 1)]
    return "\n\n".join(parts)


def _text_id(content):
    return hashlib.sha256(content.encode()).hexdigest()[:8]


def _answer_form(texts):
    """The JSON schema of an answer. It names every passage, so that none can be skipped."""
    text = {"type": "string"}
    passage = {
        "about": text,
        "theme": text,
        "people": {"type": "array", "items": text, "maxItems": 10},
        "mood": {"type": "string", "enum": MOODS},
        "story": {"type": "string", "enum": STORIES},
    }
    passages = {str(n): record(passage) for n, _ in enumerate(texts, 1)}
    return record({"passages": record(passages), "about": text, "theme": text})


def read_descriptions(songs, passages):
    """What each model said about every passage, the most trusted model first.

    Passage 0 stands for the whole song. `quotes` says whether a sentence repeats the lyrics.
    Answers about an older text of a song are left out.
    """
    texts = passages.groupby("song_id")["text"].agg(list)
    songs = songs[songs["song_id"].isin(texts.index)].set_index("song_id", drop=False)
    current = {
        song.song_id: _text_id(_show(song, texts[song.song_id])) for song in songs.itertuples()
    }
    lyrics = load_lyrics()
    rows = []
    for given in load_answers(JOB).dropna(subset="answer").itertuples():
        if given.text_id == current.get(given.id):
            runs = long_runs(lyrics[given.id])
            whole = {name: given.answer[name] for name in ("about", "theme")}
            for number, said in {"0": whole, **given.answer["passages"]}.items():
                names = {"model": given.model, "song_id": given.id, "passage": int(number)}
                # Without anyone who is named twice, or whose name is empty.
                people = [name for name in dict.fromkeys(said.get("people", [])) if name]
                quotes = not runs.isdisjoint(long_runs(said["about"]))
                rows.append(names | said | {"people": people, "quotes": quotes})
    columns = ["model", "song_id", "passage", "about", "theme", "people", "mood", "story", "quotes"]
    table = pd.DataFrame(rows, columns=columns)
    return table.sort_values("model", key=lambda names: names.map(MODELS.index), kind="stable")


def long_runs(text):
    """Every run of words in a text that is too long to repeat."""
    words = re.findall(r"\w+", re.sub(r"['’]", "", text.lower()))
    return {tuple(words[n : n + QUOTE + 1]) for n in range(len(words) - QUOTE)}
