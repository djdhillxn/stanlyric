"""Turns text into the words that the search counts, each under its usual spelling.

The songs and every query go through the same steps, here and in the page's script, so a line
typed the way it is printed always matches. Fans and transcribers spell words in many ways:
"'cause" and "cuz" both count as "because".
"""

import re
import unicodedata
from collections import Counter

from stan.corpus.words import USUAL, number_words
from stan.text import plain


def tokens(text, spellings):
    """The words of a text in plain lower-case letters. `spellings` is from `learn_spellings`."""
    return [token for form in _forms(text) for token in _spell(form, spellings)]


def learn_spellings(words):
    """The usual spelling of every way a word is written, wherever `_spell` would get it wrong.

    General forms come first, such as "em" before "Em", so that a later entry only has to say
    where it differs.
    """
    printed = {form: Counter([_letters(usual)]) for form, usual in USUAL.items()}
    for (text, usual), count in words.groupby(["text", "spelling"]).size().items():
        forms = _forms(text)
        if len(forms) == 1:
            printed.setdefault(forms[0], Counter())[_letters(usual)] += count
    # Someone can also type a word without its capitals or outer apostrophes.
    general = {}
    for form, usual in printed.items():
        for simpler in {form.lower(), form.lower().strip("'")}:
            general.setdefault(simpler, Counter()).update(usual)

    spellings = {}
    options = general | printed
    for form in sorted(options, key=lambda form: (form != form.lower(), form != form.strip("'"))):
        ((usual, _),) = options[form].most_common(1)
        if _forms(form) == [form] and " ".join(_spell(form, spellings)) != usual:
            spellings[form] = usual
    return spellings


def _forms(text):
    """The words of a text as they are written, in plain characters."""
    letters = unicodedata.normalize("NFKD", plain(text)).encode("ascii", "ignore").decode()
    return [form for form in re.findall(r"&|[A-Za-z0-9']+", letters) if form.strip("'")]


def _spell(form, spellings):
    """The usual spelling of a written word, which can be several words, as in "ninety nine"."""
    low = form.lower()
    bare = low.strip("'")
    for known in (form, low, bare):
        if known in spellings:
            return spellings[known].split()
    if bare.isdigit() and len(bare) < 10:
        return number_words(bare).split()
    if len(bare) > 3 and bare.endswith("in") and form.endswith("'"):
        return [bare + "g"]
    return _letters(bare).split()


def _letters(text):
    """Lower-case letters and digits only, word by word."""
    return " ".join(re.sub(r"[^a-z0-9 ]", "", text.lower()).split())
