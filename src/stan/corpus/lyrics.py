"""Finds each song's lyrics on LRCLIB and picks the best version.

LRCLIB often has a dozen versions of a song. Some are censored, cut for radio, or timed to
another recording. The best one matches the official length, keeps its swearing, has timestamps
that fit, and agrees with the other versions.
"""

import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import yaml

from stan.corpus.songs import SCOPE, core_title, song_key
from stan.sources import lrclib
from stan.text import plain

TIMESTAMP = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\]\s*(.*)")
# Only for spotting censored versions. Measuring profanity needs a proper word list.
SWEARING = re.compile(
    r"\w*fuck[\w']*|\w*shit[\w']*|bitch[\w']*|nigg[\w']*|ass|dick[\w']*|puss(?:y|ies)|hoes?"
)
CLOSE_ENOUGH = 3  # seconds between a version's length and the official recording's


def build_lyrics(songs, refresh=False):
    """Return three tables: one row per song with lyrics, per timed line and per timed word."""
    client = lrclib.make_client(refresh)
    songs = songs[~songs["is_skit"]]
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(lambda song: find_versions(client, song), songs.itertuples()))

    lyrics, lines, words = [], [], []
    for song, versions in zip(songs.itertuples(), found, strict=True):
        best = pick_version(versions, song.seconds)
        if not best:
            continue
        best["versions"] = len(versions)
        timed_lines, timed_words = read_timing(best) if best["timed"] else ([], [])
        best["word_timed"] = bool(timed_words)
        lyrics.append({"song_id": song.song_id, **best})
        lines += [{"song_id": song.song_id, **line} for line in timed_lines]
        words += [{"song_id": song.song_id, **word} for word in timed_words]
    # The rest only served to pick a version.
    kept = ["song_id", "text", "words", "timed", "word_timed", "lrclib_id", "versions", "agreeing"]
    return pd.DataFrame(lyrics)[kept], pd.DataFrame(lines), pd.DataFrame(words)


def find_versions(client, song):
    """Every LRCLIB version of a song, searched under its own artist and under Eminem."""
    filed_as = SCOPE["lrclib"].get(song.title, {})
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

    # Censored entries often outnumber the original.
    most_swearing = max(c["swear_words"] for c in choices)
    choices = [c for c in choices if c["swear_words"] >= 0.9 * most_swearing]

    # Some are cut short, so prefer the longest text that at least two entries share.
    def quality(choice):
        shared = votes[choice["wording"]] > 1
        close_in_length = -choice["seconds_off"]
        return choice["timed"], shared, choice["words"], choice["word_timed"], close_in_length

    best = max(choices, key=quality)
    return best | {"agreeing": votes[best["wording"]]}


def _same_song(one, other):
    """Whether two texts share most of their words."""
    one, other = Counter(one.split()), Counter(other.split())
    return 2 * (one & other).total() > 0.6 * (one.total() + other.total())


def _judge(version, seconds):
    text = plain(version["plainLyrics"] or "")
    words = _words(text)
    length = version["duration"] or 0
    lines = _parse(version["syncedLyrics"])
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


def _parse(synced):
    """(start in seconds, text) for each line of an LRC file."""
    matches = (TIMESTAMP.match(line) for line in (synced or "").splitlines())
    return [(int(m[1]) * 60 + float(m[2]), plain(m[3]).strip()) for m in matches if m]


def read_timing(version):
    """Return the version's lines and words with their times in seconds.

    There are no words unless LRCLIB has a word file that covers the whole text.
    """
    if version["word_timed"]:
        # The base loader keeps every value as text. Others turn the words "no" and "on" into
        # true or false.
        file = yaml.load(version["word_file"], yaml.CBaseLoader)["lines"]
        file = [line for line in file if line["words"]]
        words = [
            {
                "line": number,
                "start": _seconds(word["start_ms"]),
                "text": plain(word["text"]).strip(),
            }
            for number, line in enumerate(file, 1)
            for word in line["words"]
        ]
        if len(words) >= 0.95 * version["words"]:
            lines = [
                (_seconds(line["start_ms"]), _seconds(line["end_ms"]), plain(line["text"]))
                for line in file
            ]
            return _number(lines), words

    # A line lasts until the next timestamp. Blank lines mark where the vocals pause.
    stamps = _parse(version["synced"])
    ends = [start for start, _ in stamps[1:]] + [None]
    lines = [(start, end, text) for (start, text), end in zip(stamps, ends, strict=True) if text]
    return _number(lines), []


def _number(lines):
    return [
        {"line": number, "start": start, "end": end, "text": text.strip()}
        for number, (start, end, text) in enumerate(lines, 1)
    ]


def _seconds(milliseconds):
    return int(milliseconds) / 1000
