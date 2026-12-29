"""Finds each song's lyrics on LRCLIB and picks the best version.

LRCLIB often has a dozen versions of a song. Some are censored, cut for radio, or timed to
another recording. The best one matches the official length, keeps its swearing, has timestamps
that fit, and agrees with the other versions.
"""

import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from stan.corpus.lines import TIMESTAMP, lay_out, parse_stamps
from stan.corpus.songs import SCOPE, aliases, core_title, song_key
from stan.corpus.words import describe_words, find_repeats
from stan.sources import lrclib
from stan.text import plain

# Only for spotting censored versions. Measuring profanity needs a proper word list.
SWEARING = re.compile(
    r"\w*fuck[\w']*|\w*shit[\w']*|bitch[\w']*|nigg[\w']*|ass|dick[\w']*|puss(?:y|ies)|hoes?"
)
CLOSE_ENOUGH = 3  # seconds between a version's length and the official recording's
LINE_COLUMNS = "song_id line stanza heading named start end repeated text".split()
WORD_COLUMNS = "song_id line word start text spelling sounds syllables guessed ad_lib".split()


def build_lyrics(songs, refresh=False):
    """Return three tables: one row per song with lyrics, per line and per word."""
    client = lrclib.make_client(refresh)
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(lambda song: find_versions(client, song), songs.itertuples()))

    lyrics, lines, words = [], [], []
    for song, versions in zip(songs.itertuples(), found, strict=True):
        best = pick_version(versions, song.seconds)
        if not best:
            continue
        people = {name.lower(): p for p in song.performers for name in [p, *aliases(p)]}
        song_lines, song_words, precision = lay_out(best, people)
        lines.append(song_lines.assign(song_id=song.song_id))
        words.append(song_words.assign(song_id=song.song_id))
        lyrics.append(
            {
                "song_id": song.song_id,
                "timed": precision is not None,
                "word_timed": precision == "word",
                "lrclib_id": best["lrclib_id"],
                "versions": len(versions),
                "agreeing": best["agreeing"],
            }
        )
    words = describe_words(pd.concat(words, ignore_index=True))
    repeats = find_repeats(words).assign(repeated=True)
    lines = pd.concat(lines).merge(repeats, on=["song_id", "line"], how="left")
    lines["repeated"] = lines["repeated"].notna()
    lyrics = pd.DataFrame(lyrics)
    lyrics.insert(1, "words", lyrics["song_id"].map(words["song_id"].value_counts()))
    return lyrics, lines[LINE_COLUMNS], words[WORD_COLUMNS]


def find_versions(client, song):
    """Every LRCLIB version of a song, searched under its own artist and under Eminem."""
    filed_as = SCOPE["lrclib"].get(song.song_id, {})
    if "ids" in filed_as:
        return [lrclib.entry(client, id) for id in filed_as["ids"]]
    title = filed_as.get("title", song.title)
    artists = [filed_as["artist"]] if "artist" in filed_as else [song.artist, "Eminem"]
    query = re.sub(r"[()\[\]]", " ", core_title(title))
    found = {}
    for artist in dict.fromkeys(artists):
        for version in lrclib.search(client, query, artist):
            if _version_key(version["trackName"]) == song_key(title):
                found[version["id"]] = version
    return list(found.values())


def _version_key(name):
    """Match titles written like 'Lean Back - Remix' as well as 'Lean Back (Remix)'."""
    return song_key(re.sub(r"\s+-\s+(.+)$", r" (\1)", name))


def pick_version(versions, seconds):
    """Choose the best version of a song, or None if LRCLIB has no lyrics for it."""
    judged = [_judge(version, seconds) for version in versions]
    choices = [c for c in judged if c["words"]]
    if not choices:
        return None
    close = [c for c in choices if c["seconds_off"] <= CLOSE_ENOUGH] or choices
    votes = Counter(c["wording"] for c in close)

    # Some entries hold a fragment or another song's words. Find the text with the most words
    # behind it, counting every entry that matches it, and drop the entries that don't.
    def support(text):
        return sum(votes[t] * len(t.split()) for t in votes if _same_song(text, t))

    usual = max(votes, key=support)
    choices = [c for c in choices if c["wording"] in votes and _same_song(c["wording"], usual)]
    texts = list(dict.fromkeys(choice["text"] for choice in choices))

    # Censored entries often outnumber the original.
    most_swearing = max(c["swear_words"] for c in choices)
    choices = [c for c in choices if c["swear_words"] >= 0.9 * most_swearing]

    # Some are cut short, so prefer the longest text that at least two entries share.
    def quality(choice):
        shared = votes[choice["wording"]] > 1
        close_in_length = -choice["seconds_off"]
        return choice["timed"], shared, choice["words"], choice["word_timed"], close_in_length

    best = max(choices, key=quality)
    return best | {"agreeing": votes[best["wording"]], "texts": texts}


def _same_song(one, other):
    """Whether two texts share most of their words."""
    one, other = Counter(one.split()), Counter(other.split())
    return 2 * (one & other).total() > 0.6 * (one.total() + other.total())


def _judge(version, seconds):
    text = TIMESTAMP.sub("", plain(version["plainLyrics"] or ""))
    words = _words(text)
    length = version["duration"] or 0
    lines = parse_stamps(version["syncedLyrics"])
    starts = [start for start, _ in lines]
    in_order = bool(starts) and starts == sorted(starts) and starts[-1] <= length + 1
    covered = len(_words(" ".join(line for _, line in lines)))
    return {
        "lrclib_id": version["id"],
        "text": text,
        "wording": " ".join(words),
        "words": len(words),
        "swear_words": sum(bool(SWEARING.fullmatch(word)) for word in words),
        "seconds_off": 0 if pd.isna(seconds) else abs(length - seconds),
        "timed": in_order and covered >= 0.95 * len(words),
        "word_timed": version["hasWordSync"],
        "synced": version["syncedLyrics"],
        "word_file": version["lyricsfile"],
    }


def _words(text):
    return re.findall(r"[a-z0-9']+", text.lower())
