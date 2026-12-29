"""Builds the index that the portfolio page searches, without giving the lyrics away.

A search needs to know which words are in which song, which of them stand side by side, and about
where. Anyone can open the page's files, and all of that in full is enough to put most lyrics back
together. So the index holds less than it could:

- Words that stand side by side are listed so that nobody can read more than three in a row.
- Places are blocks of about eight lines.
"""

import math
from collections import Counter, defaultdict
from itertools import batched, pairwise
from urllib.parse import urlparse

import pandas as pd

from stan.ir.spelling import learn_spellings, tokens

LONGEST_RUN = 3  # words
BLOCK = 8  # lines
K1, B = 1.5, 0.75  # BM25's usual settings, for repeated words and for long songs
LEAST = 1.0  # what a word or pair weighs at the least, however many songs have it
# Phrases that fans know. Their words are always listed side by side, and the page shows them.
FAMOUS = [
    "moms spaghetti",
    "knees weak",
    "dear slim",
    "real slim",
    "please stand",
    "sorry mama",
    "purple pills",
    "toy soldiers",
    "cleaning out",
]
TIERS = {1: "Studio Album", 2: "D12 / BME / Soundtrack", 3: "Guest Verse"}
PLAYERS = {
    "spotify.com": "Spotify",
    "music.apple.com": "Apple Music",
    "tidal.com": "Tidal",
    "deezer.com": "Deezer",
    "youtube.com": "YouTube",
}


def split_words(words, spellings=None):
    """One row for each word that the search counts, and the spellings used to tell them apart."""
    # A censored word counts as the word it stands for.
    censored = words["text"].str.contains("*", regex=False)
    words = words.assign(text=words["text"].mask(censored, words["spelling"]))
    if spellings is None:
        spellings = learn_spellings(words)
    found = {text: tokens(text, spellings) for text in words["text"].unique()}
    words = words.assign(token=words["text"].map(found)).explode("token")
    return words.dropna(subset="token").reset_index(drop=True), spellings


def build_index(songs, lines, words, spellings=None):
    """Everything the page needs to search the songs, in the form that its script reads."""
    songs = songs[songs["song_id"].isin(words["song_id"].unique())]
    songs = songs.assign(word_count=songs["song_id"].map(words["song_id"].value_counts()))
    number = {song_id: n for n, song_id in enumerate(songs["song_id"])}
    blocks = find_blocks(lines)
    words, spellings = split_words(words, spellings)
    words = words.merge(blocks, on=["song_id", "line"])
    vocabulary = sorted(words["token"].unique())
    word_id = {token: id for id, token in enumerate(vocabulary)}

    places = [defaultdict(Counter) for _ in vocabulary]  # word -> song -> block -> uses
    texts = [[] for _ in number]
    for song_id, token, block in words[["song_id", "token", "first"]].itertuples(index=False):
        song, id = number[song_id], word_id[token]
        places[id][song][block] += 1
        texts[song].append(id)

    songs_with = Counter(pair for text in texts for pair in set(pairwise(text)))
    famous = {tuple(map(word_id.get, phrase.split())) for phrase in FAMOUS}
    pairs = {}
    for song, text in enumerate(texts):
        for pair, uses in choose_pairs(text, songs_with, famous):
            pairs.setdefault(pair, [songs_with[pair]]).extend((song, uses))

    sizes = pd.Series([len(text) for text in texts])
    skits = songs["is_skit"].to_numpy()
    layouts = dict(list(blocks.drop_duplicates(["song_id", "first"]).groupby("song_id")))
    return {
        "schema_version": 3,
        "aliases": spellings,
        "bm25": {"k1": K1, "b": B, "min_idf": LEAST},
        "avgdl": round(float(sizes[~skits].mean()), 4),
        "avgdl_skit": round(float(sizes[skits].mean()), 4),
        "doc_lens": sizes.tolist(),
        "docs": [_describe(song, layouts[song.song_id]) for song in songs.itertuples()],
        "vocab": vocabulary,
        "idf": [round(rarity(len(found), len(texts)), 4) for found in places],
        # For each word: [song, how often, the first line of each block it is in], and so on.
        "postings": [
            [[song, uses.total(), sorted(uses)] for song, uses in found.items()] for found in places
        ],
        # For each pair: how many songs have it, then a song, how often, a song, how often.
        "bigrams": {f"{one},{other}": entry for (one, other), entry in pairs.items()},
    }


def rarity(songs_with, songs):
    """BM25's weight for a word or pair, by how many of the songs have it."""
    return max(math.log((songs - songs_with + 0.5) / (songs_with + 0.5)), LEAST)


def choose_pairs(text, songs_with, famous=()):
    """The pairs of neighboring words to list for a song, and how often it has them.

    The famous ones come first, then the ones that the fewest songs have, and then those that this
    song repeats. A pair is left out if someone could read more than `LONGEST_RUN` words with it.
    """
    pairs = list(pairwise(text))
    uses = Counter(pairs)
    runs = defaultdict(set)
    for run in zip(*(pairs[n:] for n in range(LONGEST_RUN)), strict=False):
        for pair in run:
            runs[pair].add(frozenset(run))
    chosen = set()
    for pair in sorted(uses, key=lambda p: (p not in famous, songs_with[p], -uses[p], p)):
        if not any(run - {pair} <= chosen for run in runs[pair]):
            chosen.add(pair)
    return [(pair, uses[pair]) for pair in sorted(chosen)]


def check_index(index, words):
    """Stop if lyrics could be read from an index, however it was made."""
    listed = defaultdict(set)
    for pair, (_, *found) in index["bigrams"].items():
        for song, _ in batched(found, 2):
            listed[song].add(tuple(map(int, pair.split(","))))
    word_id = {token: id for id, token in enumerate(index["vocab"])}
    texts = split_words(words, index["aliases"])[0].groupby("song_id")["token"]
    for song, doc in enumerate(index["docs"]):
        run = 1
        for pair in pairwise(map(word_id.get, texts.get_group(doc["doc_id"]))):
            run = run + 1 if pair in listed[song] else 1
            if run > LONGEST_RUN:
                raise ValueError(f"{run} words in a row can be read from {doc['doc_id']}")
    places = {(song, line) for found in index["postings"] for song, _, at in found for line in at}
    blocks = {(song, at[0]) for song, doc in enumerate(index["docs"]) for at in doc["lines"]}
    if places - blocks or any(first % BLOCK != 1 for _, first in blocks):
        raise ValueError("A place is more exact than a block of lines")


def find_blocks(lines):
    """The block that each line is in, with its first and last line, stanza and start."""
    last = lines.groupby("song_id")["line"].transform("max")
    # A few lines at the end of a song join the block before them.
    blocks = ((last + BLOCK // 2) // BLOCK).clip(lower=1)
    block = ((lines["line"] - 1) // BLOCK).clip(upper=blocks - 1)
    by_block = lines.groupby(["song_id", block.rename("block")])
    return lines[["song_id", "line"]].assign(
        first=by_block["line"].transform("min"),
        stanza=by_block["stanza"].transform("first"),
        start=by_block["start"].transform("first").round(1),  # of the first line that has one
        last=by_block["line"].transform("max"),
    )


def _describe(song, blocks):
    """What the page shows about a song, and where its blocks of lines are."""
    facts = {
        "doc_id": song.song_id,
        "title": song.title,
        "artist": song.artist,
        "guests": list(song.guests),
        "album": song.album,
        "track": song.track,
        "year": song.year,
        "tier": song.tier,
        "tier_label": "Skit" if song.is_skit else TIERS[song.tier],
        "is_skit": song.is_skit,
        "seconds": song.seconds,
        "word_count": song.word_count,
        "producers": list(song.producers),
        "links": _find_links(song),
    }
    facts = {name: None if fact is pd.NA else fact for name, fact in facts.items()}
    places = blocks[["first", "stanza", "start", "last"]].astype(object)
    return facts | {"lines": places.where(places.notna(), None).values.tolist()}


def _find_links(song):
    """One link to each player that has the song, and one to its credits."""
    links = {}
    for url in song.links:
        host = urlparse(url).netloc
        for domain, player in PLAYERS.items():
            if host.endswith(domain):
                links.setdefault(player, url)
    links["MusicBrainz"] = f"https://musicbrainz.org/recording/{song.recording_id}"
    return [{"label": label, "url": url} for label, url in links.items()]
