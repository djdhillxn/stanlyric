"""Checks on how the best LRCLIB version of a song is chosen."""

from itertools import count

import pytest

from stan.corpus import lyrics

VERSE = "one two three four five six seven eight nine ten eleven twelve"
OTHER_SONG = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"
ids = count()


def version(text, duration=200, stamps=(10, 20), **changes):
    """An LRCLIB entry whose words are split evenly over the given timestamps."""
    words = text.split()
    size = -(-len(words) // len(stamps)) if stamps else 0
    lines = [" ".join(words[i * size : (i + 1) * size]) for i in range(len(stamps))]
    synced = [f"[{s // 60:02d}:{s % 60:02d}.00] {t}" for s, t in zip(stamps, lines, strict=True)]
    return {
        "id": next(ids),
        "plainLyrics": text,
        "syncedLyrics": "\n".join(synced) or None,
        "duration": duration,
        "hasWordSync": False,
        "lyricsfile": None,
    } | changes


def test_an_uncensored_version_beats_many_censored_ones():
    clean = [version(VERSE + " heck") for _ in range(9)]
    original = version(VERSE + " shit")
    assert lyrics.pick_version([*clean, original], 200)["lrclib_id"] == original["id"]


def test_another_songs_words_are_rejected_even_with_more_swearing():
    right = [version(VERSE), version(VERSE)]
    wrong = version(OTHER_SONG + " shit shit")
    assert lyrics.pick_version([*right, wrong], 200)["text"] == VERSE


def test_a_fragment_does_not_beat_the_full_text():
    fragments = [version("one two three") for _ in range(3)]
    assert lyrics.pick_version([*fragments, version(VERSE)], 200)["text"] == VERSE


def test_a_text_two_entries_share_beats_a_longer_one_nobody_else_has():
    shared = [version(VERSE), version(VERSE)]
    assert lyrics.pick_version([*shared, version(VERSE + " la la la")], 200)["text"] == VERSE


@pytest.mark.parametrize(
    ("stamps", "timed"),
    [((10, 20), True), ((20, 10), False), ((10, 250), False), ((), False)],
    ids=["fits", "out of order", "runs past the end", "none"],
)
def test_timing_must_fit_the_recording(stamps, timed):
    assert lyrics.pick_version([version(VERSE, stamps=stamps)], 200)["timed"] is timed


def test_timing_must_cover_the_whole_text():
    half = version(VERSE, syncedLyrics="[00:10.00] one two three four five six")
    assert not lyrics.pick_version([half], 200)["timed"]


def test_timing_from_another_edition_is_used_when_the_words_match():
    album = version(VERSE, stamps=())
    video = version(VERSE, duration=230)
    assert lyrics.pick_version([album, video], 200)["lrclib_id"] == video["id"]


@pytest.mark.parametrize("text", [None, "", "\u266a"])
def test_no_words_means_no_version(text):
    empty = version("", stamps=(), plainLyrics=text)
    assert lyrics.pick_version([empty], 200) is None


def test_a_line_ends_where_the_next_begins_or_the_vocals_pause():
    synced = "[00:01.00] one two\n[00:03.50] three\n[00:05.00]\n[00:30.00] four"
    lines, words = lyrics.read_timing({"synced": synced, "word_timed": False})
    assert [(line["start"], line["end"]) for line in lines] == [(1, 3.5), (3.5, 5), (30, None)]
    assert words == []


WORD_FILE = """
lines:
- {text: one two, start_ms: 1000, end_ms: 1900, words: [
    {text: 'one ', start_ms: 1000}, {text: two, start_ms: 1500}]}
- {text: No, start_ms: 3500, end_ms: 4000, words: [{text: No, start_ms: 3500}]}
"""


def test_a_word_file_supplies_both_lines_and_words():
    version = {"words": 3, "word_timed": True, "word_file": WORD_FILE, "synced": ""}
    lines, words = lyrics.read_timing(version)
    assert [(line["start"], line["end"]) for line in lines] == [(1, 1.9), (3.5, 4)]
    assert [(word["line"], word["start"], word["text"]) for word in words] == [
        (1, 1, "one"),
        (1, 1.5, "two"),
        (2, 3.5, "No"),
    ]


def test_a_word_file_for_a_shorter_text_is_ignored():
    synced = "[00:01.00] one two three four five six"
    version = {"words": 6, "word_timed": True, "word_file": WORD_FILE, "synced": synced}
    lines, words = lyrics.read_timing(version)
    assert len(lines) == 1 and words == []
