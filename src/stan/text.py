"""Small text helpers shared by the sources and the corpus."""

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
