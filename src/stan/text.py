"""Small text helpers that several parts share."""

import re

QUOTE = 5  # words in a row that a sentence of ours may share with the lyrics

PLAIN = str.maketrans(
    {
        "\u2018": "'",  # curly quotes and prime marks
        "\u2019": "'",
        "\u2032": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2033": '"',
        "\u2010": "-",  # hyphens and dashes
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
        "\u0435": "e",  # a Cyrillic letter that looks like an e
        "\u2005": " ",  # an unusual space
        "\u200b": "",  # characters that don't show at all
        "\ufeff": "",
        "\x00": "",
    }
)


def plain(text):
    """Swap typographic, lookalike and invisible characters for plain ones."""
    return text.translate(PLAIN)


def long_runs(text):
    """Every run of words in a text that is too long to repeat in a sentence of ours."""
    words = re.findall(r"\w+", re.sub(r"['’]", "", text.lower()))
    return {tuple(words[n : n + QUOTE + 1]) for n in range(len(words) - QUOTE)}
