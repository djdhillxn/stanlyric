"""Measures how often the search finds the right song, and the right place in it.

The queries are famous lines and random pieces of the lyrics. About a third of the pieces come
from texts that other fans typed, at places where their words or spelling differ from ours. Those
show what happens when someone remembers a line a little differently. The last queries say what a
song is about, in words that it may not have.
"""

import random
import tomllib
from itertools import islice
from pathlib import Path

import pandas as pd

from stan.corpus.lines import split_lines
from stan.corpus.lyrics import find_versions, pick_version
from stan.ir.index import build_index
from stan.ir.meaning import build_meaning
from stan.ir.search import Search
from stan.ir.spelling import tokens
from stan.sources import lrclib
from stan.vectors import BEST, SMALL, load_vectors

FAMOUS = tomllib.loads((Path(__file__).parent / "famous_lines.toml").read_text())
ABOUT = tomllib.loads((Path(__file__).parent / "searches.toml").read_text())
SIZES = {"3-5 words": (3, 5), "6-12 words": (6, 12)}
PIECES = 2  # of each size, from each song and each source


def evaluate(songs, lines, words, passages=None):
    """How often a right song comes first / in the top 5, as steps are added to the search.

    What the songs are about can only be added once their passages have been described.
    """
    queries = list_queries(songs, lines)
    kinds = queries["kind"]
    index = build_index(songs, lines, words)
    as_typed = build_index(songs, lines, words, spellings={})
    by_words = Search(index)
    searches = {
        "words as typed": Search(as_typed | {"bigrams": {}}),
        "+ usual spelling": Search(index | {"bigrams": {}}),
        "+ neighboring words": by_words,
    }
    vectors = dict.fromkeys(searches, [None] * len(queries))
    if passages is not None:
        for name, model in {"+ meaning": SMALL, "+ meaning, big model": BEST}.items():
            searches[name] = Search(index, build_meaning(index, passages, model))
            vectors[name] = load_vectors(model, queries["text"])

    table = {"searches": queries.groupby(kinds, sort=False).size()}
    for name, search in searches.items():
        rows = zip(queries["text"], queries["right"], vectors[name], strict=True)
        ranks = [_rank(search, *row) for row in rows]
        table[name] = pd.Series(ranks).groupby(kinds, sort=False).agg(_sum_up)
    ours = queries[queries["lines"].astype(bool)]
    places = pd.Series([_in_place(by_words, query) for query in ours.itertuples()], ours.index)
    table["right place"] = places.groupby(kinds, sort=False).mean().map("{:.0%}".format)
    return pd.DataFrame(table).fillna("")


def list_queries(songs, lines):
    """All queries, with the songs that count as right, and the lines if they are from our text."""
    songs = songs[~songs["is_skit"] & songs["song_id"].isin(lines["song_id"].unique())]
    ids = songs.set_index("title")["song_id"]
    queries = [("famous lines", line, [ids[title]], []) for line, title in FAMOUS.items()]
    queries += cut_pieces(songs, lines)
    for text, titles in ABOUT.items():
        queries.append(("what it is about", text, [ids[title] for title in titles], []))
    return pd.DataFrame(queries, columns=["kind", "text", "right", "lines"])


def cut_pieces(songs, lines):
    """Pieces of every song: from our text, with the lines they are on, and from other fans'."""
    client, rng, pieces = lrclib.make_client(), random.Random(8), []
    texts = lines.groupby("song_id")["text"].agg(list)
    for song in songs.itertuples():
        ours = texts[song.song_id]
        said = [(word, n) for n, line in enumerate(ours, 1) for word in tokens(line, {})]
        best = pick_version(find_versions(client, song), song.seconds)
        others = [split_lines(text, {})["text"] for text in best["texts"] if text != best["text"]]
        for size, lengths in SIZES.items():
            ours_cut = _cut([ours], lengths, rng)
            others_cut = islice(_cut(others, lengths, rng), 20 * PIECES)
            others_cut = (piece for piece in others_cut if not _find(piece, said))
            for source, cut in (("our text", ours_cut), ("another fan's text", others_cut)):
                for piece in islice(cut, PIECES):
                    kind, found = f"{size} of {source}", _find(piece, said)
                    pieces.append((kind, piece, [song.song_id], found))
    return pieces


def _cut(texts, lengths, rng):
    """Random pieces of some texts, without end."""
    texts = [" ".join(text).split() for text in texts]
    while texts:
        text, length = rng.choice(texts), rng.randint(*lengths)
        start = rng.randrange(max(len(text) - length, 1))
        yield " ".join(text[start : start + length])


def _find(piece, said):
    """The lines where a song says this. `said` is every word of the song, with its line."""
    words, song = tokens(piece, {}), [word for word, _ in said]
    return [n for i, (_, n) in enumerate(said) if song[i : i + len(words)] == words]


def _rank(search, text, right, vector):
    """The place of the first right song in the results, or infinity if there is none."""
    found = [search.songs[song]["doc_id"] for song, _ in search.rank(text, vector=vector)]
    return next((place for place, song in enumerate(found, 1) if song in right), float("inf"))


def _in_place(search, query):
    """Whether the block of lines that the search points to has the words."""
    ids = [song["doc_id"] for song in search.songs]
    first, _, _, last = search.locate(query.text, ids.index(query.right[0]))
    return any(first <= line <= last for line in query.lines)


def _sum_up(ranks):
    return f"{(ranks == 1).mean():.0%} / {(ranks <= 5).mean():.0%}"
