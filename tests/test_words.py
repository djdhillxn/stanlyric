"""Checks on how words are spelled, how they sound, and which of them are ad-libs."""

import pandas as pd
import pytest

from stan.corpus import words

VOWELS = "AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW"
CONSONANTS = "B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH"
DICTIONARY = {
    "a.": "EY1",
    "b.": "B IY1",
    "bat": "B AE1 T",
    "bats": "B AE1 T S",
    "because": "B IH0 K AO1 Z",
    "bomb": "B AA1 M",
    "bus": "B AH1 S",
    "calling": "K AO1 L IH0 NG",
    "cousin": "K AH1 Z AH0 N",
    "d.": "D IY1",
    "dad": "D AE1 D",
    "forty": "F AO1 R T IY0",
    "free": "F R IY1",
    "goin": "G OY1 N",
    "going": "G OW1 IH0 NG",
    "gun": "G AH1 N",
    "hit": "HH IH1 T",
    "nine": "N AY1 N",
    "ride": "R AY1 D",
    "run": "R AH1 N",
    "running": "R AH1 N IH0 NG",
    "shit": "SH IH1 T",
    "step": "S T EH1 P",
    "twelve": "T W EH1 L V",
    "wit": "W IH1 T",
    "witty": "W IH1 T IY0",
    "yeah": "Y AE1",
}


@pytest.fixture
def known(monkeypatch):
    monkeypatch.setattr(words, "load_sounds", lambda: DICTIONARY)
    return words.load_known()


def table(*stanzas):
    """The words of a song, given as stanzas of lines."""
    lines = [(number, line) for number, stanza in enumerate(stanzas) for line in stanza]
    rows = [
        {"song_id": "a", "stanza": stanza, "line": number, "text": word}
        for number, (stanza, line) in enumerate(lines, start=1)
        for word in line.split()
    ]
    return pd.DataFrame(rows)


@pytest.mark.parametrize(
    ("written", "usual"),
    [("runnin'", "running"), ("Runnin", "running"), ("goin", "going"), ("cousin", "cousin")]
    + [("'Cuz", "because"), ("'em", "them"), ("Em", "em"), ("yo'", "your"), ("yo", "yo")]
    + [("freeee", "free"), ("yeahhh", "yeah"), ("9", "nine"), ("bomb", "bomb")],
)
def test_a_word_is_counted_under_its_usual_spelling(known, written, usual):
    assert words.usual_spelling(written, known) == usual


@pytest.mark.parametrize(
    ("digits", "said"),
    [("0", "zero"), ("06", "oh six"), ("48", "forty eight"), ("106", "one oh six")]
    + [("300", "three hundred"), ("1999", "nineteen ninety nine"), ("2001", "two thousand one")]
    + [("10000", "ten thousand")],
)
def test_numbers_are_spelled_the_way_they_are_said(digits, said):
    assert words.usual_spelling(digits, {}) == said


@pytest.mark.parametrize(
    ("word", "sounds"),
    [("callin'", "K AO1 L IH0 N"), ("goin", "G OW1 IH0 N"), ("'Cause", "K AH0 Z")]
    + [("steps", "S T EH1 P S"), ("guns", "G AH1 N Z"), ("bus's", "B AH1 S IH0 Z")]
    + [("bombed", "B AA1 M D"), ("batted", "B AE1 T IH0 D"), ("ridaz", "R AY1 D AH0 Z")]
    + [("wittiest", "W IH1 T IY0 AH0 S T"), ("wittiness", "W IH1 T IY0 N AH0 S")]
    + [("A.B.", "EY1 B IY1"), ("AB", "EY1 B IY1"), ("D12", "D IY1 T W EH1 L V")]
    + [("niggaz", "N IH1 G AH0 Z"), ("49", "F AO1 R T IY0 N AY1 N")],
)
def test_slang_and_endings_build_on_known_words(known, word, sounds):
    assert words.say(word, known) == (sounds, False)


def test_other_words_are_guessed_and_marked(known):
    assert words.say("stepdad", known) == ("S T EH1 P D AE1 D", True)
    assert words.say("batshit", known) == ("B AE1 T SH IH1 T", True)
    assert words.say("zib", known) == ("Z IH0 B", True)


def test_every_word_said_gets_a_numbered_row(known):
    song = words.describe_words(table(['"Yeah, - bat!', "ナイフ ? 9mm"]))
    assert song["text"].tolist() == ['"Yeah,', "bat!", "ナイフ", "9mm"]
    assert song["word"].tolist() == [1, 2, 1, 2]
    assert song["spelling"].tolist() == ["yeah", "bat", "ナイフ", "9mm"]
    assert song["syllables"].fillna(0).tolist() == [1, 1, 0, 1]


def test_words_in_brackets_are_ad_libs(known):
    song = words.describe_words(table(["run (yeah, yeah) run", "bat(s) (free", "bat) run"]))
    assert song.loc[song["ad_lib"], "text"].tolist() == ["(yeah,", "yeah)", "(free", "bat)"]


def test_a_bracket_that_never_closes_covers_only_its_line(known):
    song = words.describe_words(table(["(yeah) run (free bat", "run"], ["run"]))
    assert song["ad_lib"].tolist() == [True, False, True, True, False, False]


def test_a_repeated_line_can_have_other_ad_libs_and_spelling(known):
    song = words.describe_words(table(["Runnin' free", "(yeah)", "running free (bat)", "(yeah)"]))
    assert words.find_repeats(song)["line"].tolist() == [3]


def test_the_slang_list_is_consistent():
    forms = [form for forms in words.SLANG["spellings"].values() for form in forms]
    assert len(forms) == len(set(forms))
    sounds = [*words.SLANG["sounds"].values(), *words.SLANG["letters"].values()]
    vowels = {vowel + stress for vowel in VOWELS.split() for stress in "012"}
    assert {sound for text in sounds for sound in text.split()} <= {*vowels, *CONSONANTS.split()}
