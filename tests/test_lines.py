"""Checks on how a song is laid out as lines with stanzas and times."""

import pytest

from stan.corpus import lines

NAMES = ["Eminem", "Proof", "Bizarre", "Royce da 5'9\"", "Mr. Porter"]
PEOPLE = {name.lower(): name for name in NAMES} | {"denaun": "Mr. Porter"}
SONG = "one two three\nfour five six\nseven eight nine\nten eleven twelve"
LONG = [f"{n}a {n}b {n}c {n}d" for n in range(1, 21)]


def version(text=SONG, **changes):
    untimed = {"timed": False, "word_timed": False, "synced": None, "word_file": None}
    return {"text": text, "texts": [text]} | untimed | changes


def word_file(*timed_lines):
    """A word file with a word every half second, from (start, text) pairs."""
    blocks = ["lines:"]
    for start, text in timed_lines:
        times = [int(1000 * (start + n / 2)) for n in range(len(text.split()) + 1)]
        words = [
            f"{{text: '{w}', start_ms: {t}}}" for w, t in zip(text.split(), times, strict=False)
        ]
        blocks.append(f"- {{end_ms: {times[-1]}, words: [{', '.join(words)}]}}")
    return "\n".join(blocks)


def headings(table):
    """The headings by line number."""
    return table.set_index("line")["heading"].dropna().to_dict()


def test_blank_lines_and_headings_start_a_stanza():
    text = "[Intro: Proof]\nyo\n\none two\nthree four\n(Chorus)\nfive six\n(Eminem, Proof)\nseven"
    table = lines.split_lines(text, PEOPLE)
    assert table["text"].tolist() == ["yo", "one two", "three four", "five six", "seven"]
    assert table["stanza"].tolist() == [1, 2, 2, 3, 4]
    assert headings(table) == {1: "[Intro: Proof]", 4: "(Chorus)", 5: "(Eminem, Proof)"}


@pytest.mark.parametrize(
    "heading",
    ["Verse 1", "Verse 2: Proof", "(Hook: 2X + (Eminem))", "Chorus 2X)", "*Laughter*", "[Skit]"]
    + ["(Royce da 5'9\")", "(Proof & Bizarre)"],
)
def test_headings_are_not_lyrics(heading):
    table = lines.split_lines(f"one\n{heading}\ntwo", PEOPLE)
    assert table["text"].tolist() == ["one", "two"]
    assert headings(table) == {2: heading}


@pytest.mark.parametrize(
    "lyric",
    ["Hook it up", "Verse like a champ (yeah)", "(Yeah, yeah)", "**** you **** ****", "Proof"],
)
def test_lyrics_that_look_like_headings_are_kept(lyric):
    assert lines.split_lines(lyric, PEOPLE)["text"].tolist() == [lyric]


def test_a_speaker_becomes_a_heading_without_starting_a_stanza():
    table = lines.split_lines("Proof: one two\nEminem: three\nListen: four", PEOPLE)
    assert headings(table) == {1: "Proof", 2: "Eminem"}
    assert table["text"].tolist() == ["one two", "three", "Listen: four"]
    assert table["stanza"].tolist() == [1, 1, 1]


def test_a_text_without_stanzas_borrows_them_from_the_closest_version():
    close = "one two\nthree\n\nfour five 6\n\nseven eight nine ten eleven twelve"
    other_song = "alpha beta\n\ngamma\n\ndelta"
    table, _, _ = lines.lay_out(version(texts=[SONG, other_song, close]), PEOPLE)
    assert table["stanza"].tolist() == [1, 2, 3, 3]


@pytest.mark.parametrize(
    ("heading", "named"),
    [
        ("[Verse 1: Proof]", ["Proof"]),
        ("(Denaun, Eminem & Proof)", ["Eminem", "Proof", "Mr. Porter"]),
    ]
    + [("Chorus: Eminem + (Proof)", ["Eminem"]), ("[Chorus]", None), ("[Eminem & Dido]", None)],
)
def test_a_heading_in_any_version_can_name_who_performs_its_stanza(heading, named):
    other = f"{heading}\none two three\nfour five 6\n\nseven eight nine\nten eleven twelve"
    table, _, _ = lines.lay_out(version(texts=[SONG, other]), PEOPLE)
    assert table["named"].dropna().to_dict() == ({0: named, 1: named} if named else {})


def test_people_who_take_turns_in_a_stanza_do_not_perform_all_of_it():
    talk = "Proof: one two three\nEminem: four five six\n\nBizarre: seven eight nine\nten eleven"
    table, _, _ = lines.lay_out(version(talk), PEOPLE)
    assert table["named"].dropna().to_dict() == {2: ["Bizarre"], 3: ["Bizarre"]}


def test_lines_are_traced_through_a_small_fix():
    fixed = [*LONG[:3], "4a fixed 4c 4d", *LONG[4:9], "10a 10b", "10c 10d", *LONG[10:], "new"]
    assert lines.trace_lines(fixed, LONG) == [*range(1, 11), *range(10, 21), 20]


def test_lines_are_not_traced_through_a_rewrite_or_a_cut():
    assert lines.trace_lines([*LONG[:15], *["another verse of words"] * 5], LONG) is None
    assert lines.trace_lines(LONG[:15], LONG) is None


def test_a_line_ends_where_the_next_begins_or_the_vocals_pause():
    synced = "[00:01.00] one two three\n[00:03.50] four five six\n[00:05.00]\n"
    synced += "[00:30.00] seven eight nine\n[00:32.00] ten eleven twelve"
    table, words, precision = lines.lay_out(version(timed=True, synced=synced), PEOPLE)
    assert precision == "line"
    assert words["start"].isna().all()
    assert table["start"].tolist() == [1, 3.5, 30, 32]
    assert table["end"].tolist()[:3] == [3.5, 5, 32]
    assert table["end"].isna().tolist() == [False, False, False, True]


def test_times_from_a_censored_file_go_to_the_uncensored_words():
    text = SONG.replace("five", "shit")
    file = word_file((1, "one two three four"), (3, "**** six"), (9, "seven eight nine ten eleven"))
    file += "\n- {end_ms: 12000, words: [{text: twelve, start_ms: 11500}]}"
    timed = version(text, timed=True, word_timed=True, word_file=file, synced="")
    table, words, precision = lines.lay_out(timed, PEOPLE)
    assert precision == "word"
    assert table["text"].tolist() == text.splitlines()
    assert table["start"].tolist() == [1, 2.5, 9, 10.5]
    assert table["end"].tolist() == [2.5, 4, 10.5, 12]
    assert words[words["text"] == "shit"]["start"].tolist() == [3]


def test_a_word_file_that_skips_lines_is_ignored():
    synced = "[00:01.00] one two three\n[00:03.00] four five six\n[00:05.00] seven eight nine\n"
    synced += "[00:07.00] ten eleven twelve"
    file = word_file((1, "one two three"), (5, "seven eight nine"), (7, "ten eleven twelve"))
    timed = version(timed=True, word_timed=True, word_file=file, synced=synced)
    table, _, precision = lines.lay_out(timed, PEOPLE)
    assert precision == "line"
    assert table["start"].tolist() == [1, 3, 5, 7]


def test_a_song_without_times_still_has_lines():
    table, _, precision = lines.lay_out(version(), PEOPLE)
    assert precision is None
    assert table["line"].tolist() == [1, 2, 3, 4]
    assert table["start"].isna().all()
