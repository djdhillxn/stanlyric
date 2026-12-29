"""Describes every word of the lyrics: its usual spelling, its sounds, and whether it is an ad-lib.

Transcribers spell the same word in many ways, so words are counted under one usual spelling. Sounds
are written as in the CMU Pronouncing Dictionary. "Stan" is "S T AE1 N": one symbol for each sound,
with a digit after every vowel for its stress (1 is the strongest, 2 is weaker and 0 is none).
`slang.toml` adds slang and names to the dictionary, and whatever neither of them has gets a guess.
"""

import re
import tomllib
import unicodedata
from pathlib import Path

import pandas as pd

from stan.sources.cmudict import load_sounds

SLANG = tomllib.loads((Path(__file__).parent / "slang.toml").read_text())
USUAL = {form: usual for usual, forms in SLANG["spellings"].items() for form in forms}

# Endings that can follow a known word. Z and D change with the sound before them.
ENDINGS = {
    "'ll": "AH0 L",
    "'ve": "AH0 V",
    "'re": "ER0",
    "'d": "D",
    "'s": "Z",
    "ness": "N AH0 S",
    "less": "L AH0 S",
    "est": "AH0 S T",
    "ing": "IH0 NG",
    "in'": "IH0 N",
    "in": "IH0 N",
    "ed": "D",
    "er": "ER0",
    "ly": "L IY0",
    "y": "IY0",
    "a": "AH0",
    "s": "Z",
    "es": "Z",
    "z": "Z",
}
HISSING = {"S", "Z", "SH", "ZH", "CH", "JH"}
VOICELESS = {"P", "T", "K", "F", "TH", "S", "SH", "CH"}

SMALL = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen"
).split()
TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()


def describe_words(words):
    """Add what we know about each word. Marks that nobody says, such as a lone "?", are dropped.

    The columns `song_id`, `stanza`, `line` and `text` must be in the order of the lyrics.
    """
    known = load_known()
    forms = pd.DataFrame([_describe(text, known) for text in words["text"].unique()])
    words = words.assign(ad_lib=_in_brackets(words))
    words = words.merge(forms.astype({"syllables": "Int64"}), on="text", how="left")
    words = words.dropna(subset="spelling")
    number = words.groupby(["song_id", "line"], sort=False).cumcount() + 1
    return words.assign(word=number).reset_index(drop=True)


def find_repeats(words):
    """The lines that say the same as an earlier line of their song. Ad-libs don't count."""
    said = words[~words["ad_lib"]].groupby(["song_id", "line"])["spelling"].agg(" ".join)
    said = said.reset_index()
    return said.loc[said.duplicated(["song_id", "spelling"]), ["song_id", "line"]]


def load_known():
    """The sounds of every word we know, by its spelling."""
    # Some variants look like other words: "goin" is in the dictionary as a name.
    dictionary = {word: sounds for word, sounds in load_sounds().items() if word not in USUAL}
    return dictionary | SLANG["sounds"]


def _describe(text, known):
    word = _core(text)
    if word:
        sounds, guessed = say(word, known)
        syllables = max(count_syllables(sounds), 1)
        spelling = usual_spelling(word, known)
    else:
        # Another alphabet has words too, but we can't say how they sound.
        sounds, syllables, guessed = None, None, False
        spelling = text if any(letter.isalpha() for letter in text) else None
    return {
        "text": text,
        "spelling": spelling,
        "sounds": sounds,
        "syllables": syllables,
        "guessed": guessed,
    }


def _core(text):
    """A word without accents or the punctuation around it."""
    letters = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    if letters == "&":
        return letters
    # Asterisks belong to a censored word, but not to a sound effect such as "*burp*".
    censored = re.sub(r"^[^\w']+|[^\w'*]+$", "", letters)
    if censored.lower() in USUAL:
        return censored
    core = re.sub(r"^[^\w']+|[^\w']+$", "", letters)
    return core if re.search(r"\w", core) else ""


def _in_brackets(words):
    """Whether each word is inside brackets, which can close on a later line of the stanza."""
    opened = words["text"].str.count(r"[({]")
    closed = words["text"].str.count(r"[)}]")
    stanza = [words["song_id"], words["stanza"]]
    closes = (opened - closed).groupby(stanza).transform("sum") == 0
    # A bracket that never closes only covers its own line.
    depth = (opened - closed).groupby([*stanza, words["line"].mask(closes, 0)]).cumsum()
    before = depth - opened + closed
    leading = words["text"].str.extract(r"^(\W*)", expand=False)
    return before + leading.str.count(r"[({]") - leading.str.count(r"[)}]") > 0


def count_syllables(sounds):
    """How many vowels there are. Each one has a digit for its stress."""
    return len(re.findall(r"\d", sounds))


# ---- Spelling ----


def usual_spelling(word, known):
    """The spelling a word is counted under, such as "because" for "'cuz"."""
    for form in _forms(word):
        if form in USUAL:
            return USUAL[form]
    if form.isdigit():
        return number_words(form)
    if len(form) > 3 and form.endswith("in"):
        signs = [form + "g" in known, form not in known, word.endswith("'")]
        if sum(signs) > 1:
            return form + "g"
    for shorter in (r"\1", r"\1\1"):
        squeezed = re.sub(r"(.)\1{2,}", shorter, form)
        if squeezed != form and squeezed in known:
            return usual_spelling(squeezed, known)
    return form


def _forms(word):
    """The ways to look a word up: as it is, in lower case, and without apostrophes around it."""
    low = word.lower()
    return [word, low, low.strip("'")]


def number_words(digits):
    """A number in words, the way people say it: 1999 is "nineteen ninety nine"."""
    n = int(digits)
    if digits[0] == "0" and n:
        return f"oh {number_words(digits[1:])}"
    if n < 20:
        return SMALL[n]
    if n < 100:
        return f"{TENS[n // 10 - 2]} {number_words(str(n % 10))}" if n % 10 else TENS[n // 10 - 2]
    size, unit = (1000, "thousand ") if n >= 10_000 or n > 999 and n % 1000 < 10 else (100, "")
    first, rest = number_words(str(n // size)), n % size
    if not rest:
        return f"{first} {unit.strip() or 'hundred'}"
    oh = "oh " if not unit and rest < 10 else ""
    return f"{first} {unit}{oh}{number_words(str(rest))}"


# ---- Sounds ----


def say(word, known):
    """The sounds of a word, and whether they are a guess."""
    usual = usual_spelling(word, known)
    sounds = _listed(word, known)
    if not sounds and (sounds := _listed(usual, known)) and word.lower().strip("'") + "g" == usual:
        sounds = sounds.removesuffix("G")  # "callin'" ends in N where "calling" ends in NG
    sounds = sounds or _with_ending(word, known) or _with_ending(usual, known)
    if sounds:
        return sounds, False
    # Initials are said by name, as in "MMLP", "D12" and "B.I.G.". The dictionary has them as "b.".
    initials = re.fullmatch(r"[A-Z]{2,5}", word)
    spaced = " ".join(word.lower()) if initials else usual.lower().replace("&", " and ")
    parts = re.findall(r"\d+|[a-z][a-z']*", spaced)
    if len(parts) < 2:
        return _piece_together(re.sub(r"[^a-z]", "", usual.lower()), known), True
    parts = [f"{part}." if len(part) == 1 and part.isalpha() else part for part in parts]
    sounds, guessed = zip(*[say(part, known) for part in parts], strict=True)
    return " ".join(sounds), any(guessed)


def _listed(word, known):
    return next((known[form] for form in _forms(word) if form in known), None)


def _with_ending(word, known):
    """The sounds of a word that adds a common ending to one that is known, such as "ridaz"."""
    for ending, sounds in ENDINGS.items():
        for stem in _stems(word.lower(), ending):
            if stem_sounds := _listed(stem, known) or _with_ending(stem, known):
                return _join(stem_sounds, _blend(stem_sounds, sounds))
    return None


def _stems(word, ending):
    """What a word could be without an ending: "dope" for "dopest", and "witty" for "wittiest"."""
    stem = word.removesuffix(ending)
    if stem == word or stem[-1:] == ending or not re.fullmatch(r"[a-z']{2,}", stem):
        return []
    if ending[0] == "'":
        return [stem]
    if not re.search(r"[aeiouy]", stem):
        return []
    stems = [stem]
    if ending[0] in "aeiy":
        stems.append(stem + "e")
        if re.search(r"[^aeiou][aeiouy][^aeiouwxy]$", stem):
            stems.reverse()  # "rida" comes from "ride", not from "rid"
        if stem[-1] == stem[-2:-1]:
            stems.append(stem[:-1])
    if stem[-1] == "i" and ending not in ("s", "z"):
        stems.append(stem[:-1] + "y")
    return stems


def _blend(stem, ending):
    """The sound of -s and -ed depends on the sound before it, as in "gats", "guns" and "roses"."""
    last = stem.split()[-1]
    if ending == "Z":
        return "IH0 Z" if last in HISSING else "S" if last in VOICELESS else "Z"
    if ending == "D":
        return "IH0 D" if last in {"T", "D"} else "T" if last in VOICELESS else "D"
    return ending


def _join(*pieces):
    """Put the pieces of a word together. A consonant on both sides of a join is said once."""
    return re.sub(r"\b([A-Z]+) \1\b", r"\1", " ".join(" ".join(pieces).split()))


def _piece_together(word, known):
    """Guess how a word sounds from as few pieces as possible: known words, or else letters."""
    best = [(0, "")]
    for end in range(1, len(word) + 1):
        options = []
        for start, (cost, sounds) in enumerate(best):
            piece = word[start:end]
            if word[start - 1 : start + 1] in ("ch", "ph", "sh"):
                cost += 0.1  # "batshit" is "bat" and "shit", not "bats" and "hit"
            if len(piece) == 1 and piece == word[start - 1 : start]:
                options.append((cost + 0.4, sounds))  # a doubled letter sounds like one
            elif piece in SLANG["letters"]:
                options.append((cost + 1.1, f"{sounds} {SLANG['letters'][piece]}"))
            elif len(piece) > 2 and _is_spoken(piece, known.get(piece)):
                options.append((cost + 1, f"{sounds} {known[piece]}"))
        best.append(min(options))
    return _join(best[-1][1])


def _is_spoken(piece, sounds):
    """Whether a piece is said as a word. Some entries, such as "nbc", are read letter by letter."""
    vowels = len(re.findall(r"[aeiouy]+", piece))
    return bool(sounds and vowels) and abs(count_syllables(sounds) - vowels) < 2
