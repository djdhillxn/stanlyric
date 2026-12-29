"""Checks on how the best LRCLIB version of a song is chosen."""

from itertools import count
from types import SimpleNamespace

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


def test_timestamps_printed_in_the_plain_text_are_not_words():
    stamped = version(VERSE, plainLyrics="[00:10.00] one two three\n[01:02.5]four five six")
    best = lyrics.pick_version([stamped], 200)
    assert (best["text"], best["words"]) == ("one two three\nfour five six", 6)


@pytest.mark.parametrize("text", [None, "", "\u266a"])
def test_no_words_means_no_version(text):
    empty = version("", stamps=(), plainLyrics=text)
    assert lyrics.pick_version([empty], 200) is None


def test_all_versions_come_along_to_lend_their_stanzas_even_censored_ones():
    one_block, stanzas = (
        version(VERSE + " shit"),
        version(VERSE.replace("seven", "\n\nseven") + " ****"),
    )
    best = lyrics.pick_version([one_block, one_block, stanzas], 200)
    assert best["texts"] == [VERSE + " shit", stanzas["plainLyrics"]]


def test_an_entry_chosen_by_hand_is_used_instead_of_a_search(monkeypatch):
    monkeypatch.setitem(lyrics.SCOPE["lrclib"], "album/skit", {"ids": [7]})
    monkeypatch.setattr(lyrics.lrclib, "entry", lambda client, id: {"id": id})
    assert lyrics.find_versions(None, SimpleNamespace(song_id="album/skit")) == [{"id": 7}]
