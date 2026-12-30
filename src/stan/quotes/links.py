"""Finds the songs in which he quotes an older one, or says its title or the name of an album.

Songs by other artists tell a phrase of his from what anyone might say.
"""

import re
from collections import Counter, defaultdict
from functools import cache
from itertools import chain, combinations

import numpy as np
import pandas as pd

from stan.corpus.words import load_known, usual_spelling
from stan.paths import PROCESSED, RAW
from stan.quotes.align import ENOUGH, Texts
from stan.sections.performers import HIM, find_performers
from stan.text import plain

OTHERS = RAW / "other_songs.parquet"  # lyrics by all kinds of artists, from the old project
CIRCLE = "eminem|d12|bad meets evil|royce|obie|50 cent|dr. dre|slim shady"  # who quote him, too
RAREST = 5  # words of a passage that set it apart
# How many songs by others may have the words. Few songs name one of his albums, so all are kept.
MOST = {"quote": 1, "title": 20, "album": np.inf}
VERSION = 0.2  # two songs that share this much of the shorter one are versions of the same song


def find_links(songs, lines, others):
    """One row per link from a newer song to an older one. `kind` says what they have in common.

    quote  a passage that they share, worth so many `bits`
    title  the newer one says the title of the older one
    album  it says the name of an older album, and `older` has that name

    `share` is how much of the shorter song a passage is, and `version` marks two versions of one
    song. Links with the same `phrase` share their rarest words. `his` says whether he performs all
    the lines.
    """
    songs = songs[~songs["is_skit"]].sort_values(["release_date", "disc", "track"])
    lines = lines[lines["song_id"].isin(songs["song_id"])]
    texts = load_texts(lines)
    links = pd.DataFrame(chain(_find_quotes(songs, texts), _find_names(songs, texts)))
    links = links[count_others(links, others["words"]) <= links["kind"].map(MOST)]
    links = links.sort_values("bits", ascending=False, ignore_index=True)

    title = songs.set_index("song_id")["title"].map(_bare)
    links["share"] = [
        len(link.words) / min(len(texts[id][0]) for id in (link.newer, link.older) if id in texts)
        for link in links.itertuples()
    ]
    same = links["newer"].map(title) == links["older"].map(title)
    links["version"] = (links["kind"] == "quote") & (same | (links["share"] > VERSION))
    links["phrase"] = _group_phrases(links)
    his = find_performers(songs, lines).map(lambda people: HIM in people)
    his = set(zip(lines["song_id"][his], lines["line"][his], strict=True))
    links["his"] = [
        his.issuperset((link.newer, line) for line in link.newer_lines)
        and his.issuperset((link.older, line) for line in link.older_lines)
        for link in links.itertuples()
    ]
    return links.drop(columns=["rarest", "near"])


# ---- Words ----


def load_texts(lines):
    """The words of each song, and the line of each word. Ad-libs and repeated lines don't count."""
    columns = ["song_id", "line", "spelling", "ad_lib"]
    words = pd.read_parquet(PROCESSED / "words.parquet", columns=columns)
    words = words[~words["ad_lib"]].merge(lines.loc[~lines["repeated"], ["song_id", "line"]])
    words = words.assign(word=words["spelling"].map(to_letters)).explode("word").dropna()
    return {
        song_id: (song["word"].tolist(), song["line"].tolist())
        for song_id, song in words.groupby("song_id", sort=False)
    }


def load_others():
    """The words of every song by an artist outside his circle that doesn't name him either."""
    others = pd.read_parquet(OTHERS, columns=["artist", "lyrics"])
    named = others["lyrics"].str.contains("eminem|slim shady", case=False)
    others = others[~others["artist"].str.contains(CIRCLE, case=False) & ~named]
    return others.assign(words=others.pop("lyrics").map(to_words))


def to_words(text):
    """The words of a text in their usual spelling, in plain letters."""
    return [word for form in re.findall(r"[A-Za-z0-9']+", plain(text)) for word in _spell(form)]


def to_letters(spelling):
    """A spelling in plain letters. It can be several words, as in "ninety nine"."""
    return re.findall("[a-z0-9]+", spelling.lower().replace("'", ""))


@cache
def _spell(form):
    return to_letters(usual_spelling(form, _load_known()))


@cache
def _load_known():
    return load_known()


# ---- Links ----


def _find_quotes(songs, texts):
    ids = [song_id for song_id in songs["song_id"] if song_id in texts]
    words = [texts[song_id][0] for song_id in ids]
    pairs = [(newer, older) for newer in range(len(ids)) for older in range(newer)]
    for (newer, older), places, passage in find_passages(words, words, pairs):
        yield {
            "newer": ids[newer],
            "older": ids[older],
            "kind": "quote",
            "newer_lines": sorted({texts[ids[newer]][1][at] for at, _ in places}),
            "older_lines": sorted({texts[ids[older]][1][at] for _, at in places}),
        } | passage


def find_passages(texts, usual, pairs):
    """Each pair of texts that share enough, where the shared words are, and which ones they are.

    `usual` are the texts that say how rare a word is.
    """
    uses = Counter(chain.from_iterable(usual))
    aligned = Texts(texts, usual)
    scores = aligned.score(pairs)
    for n in np.flatnonzero(scores >= ENOUGH):
        places = aligned.trace(*pairs[n])
        words = [texts[pairs[n][0]][at] for at, _ in places]
        size = max(last - first for first, last in zip(places[0], places[-1], strict=True))
        rarest = sorted(set(words), key=lambda word: (uses[word], word))[:RAREST]
        yield (
            pairs[n],
            places,
            {"bits": round(scores[n], 1), "words": words, "rarest": rarest, "near": size},
        )


def _find_names(songs, texts):
    albums = songs[songs["tier"] == 1].groupby("album", as_index=False)["release_date"].min()
    names = [("album", album, album, date) for album, date in albums.itertuples(index=False)]
    names += [("title", song.song_id, song.title, song.release_date) for song in songs.itertuples()]
    # The first one of each name counts: an album before a song, and a song before its remix.
    names = {tuple(to_words(_bare(name))): (kind, id, date) for kind, id, name, date in names[::-1]}
    names.pop((), None)
    for song in songs[songs["song_id"].isin(texts)].itertuples():
        words, lines = texts[song.song_id]
        own = to_words(song.title)
        for name, (kind, older, date) in names.items():
            size = len(name)
            same = tuple(own[:size]) == name or older == song.album  # a sequel, or on that album
            if date >= song.release_date or same or not set(name).issubset(words):
                continue
            said = [n for n in range(len(words)) if tuple(words[n : n + size]) == name]
            if said:
                yield {
                    "newer": song.song_id,
                    "older": older,
                    "kind": kind,
                    "newer_lines": sorted({lines[n] for n in said}),
                    "older_lines": [],
                    "bits": np.nan,
                    "words": list(name),
                    "rarest": list(name),
                    "near": size - 1,
                }


def count_others(links, texts):
    """In how many texts the rarest words of each link stand close together.

    Counting stops once there are too many.
    """
    phrases = links["rarest"].map(tuple) + links["near"].map(lambda near: (near,))
    by_word = defaultdict(set)
    for phrase in phrases:
        by_word[phrase[0]].add(phrase)
    found = Counter()
    for text in texts:
        has = set(text)
        for word in by_word.keys() & has:
            for phrase in by_word[word]:
                *words, near = phrase
                if found[phrase] <= MOST["title"] and has.issuperset(words):
                    places = [at for at, said in enumerate(text) if said == word]
                    around = (text[max(at - near, 0) : at + near + 1] for at in places)
                    found[phrase] += any(set(words).issubset(part) for part in around)
    return phrases.map(found)


def _bare(title):
    """A title without what sets a remix or a sequel apart."""
    return re.sub(r"\(.*?\)|\[|\]|\b(remix|pt|part)\b.*", "", title.lower()).strip(" ,-")


def _group_phrases(links):
    """A number for each phrase. Links that share a song and most rare words have the same one."""
    phrase = list(range(len(links)))
    rows = [
        ({link.newer, link.older}, set(link.rarest), link.kind == "quote")
        for link in links.itertuples()
    ]
    for (n, one), (m, other) in combinations(enumerate(rows), 2):
        if one[2] and other[2] and one[0] & other[0] and len(one[1] & other[1]) > RAREST / 2:
            phrase = [phrase[n] if number == phrase[m] else number for number in phrase]
    return phrase
