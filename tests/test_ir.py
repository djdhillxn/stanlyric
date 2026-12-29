"""Checks on the lyrics search: spelling, what its public files give away, ranking and cards."""

import json
import random
from itertools import pairwise

import pandas as pd
import pytest

from stan.ir.__main__ import save_files
from stan.ir.index import build_index, check_index, find_blocks, split_words
from stan.ir.insights import build_insights
from stan.ir.search import Search
from stan.ir.spelling import learn_spellings, tokens

USUAL = {"'Cause": "because", "Runnin'": "running", "a**": "ass", "99": "ninety nine"}


def make_corpus(texts, facts=None):
    """Tables like the ones in data/processed, from the lines of each song. They are all made up."""
    songs = pd.DataFrame(
        {
            "song_id": id,
            "title": f"Song {id}",
            "artist": "Eminem",
            "guests": [],
            "album": "Album",
            "track": 1,
            "year": 2000,
            "tier": 1,
            "is_skit": False,
            "seconds": 200,
            "producers": [],
            "links": [],
            "recording_id": "123",
        }
        | (facts or {}).get(id, {})
        for id in texts
    )
    lines = pd.DataFrame(
        {
            "song_id": id,
            "line": n,
            "stanza": 1,
            "start": 10.0 * n,
            "repeated": text in texts[id][: n - 1],
            "text": text,
        }
        for id in texts
        for n, text in enumerate(texts[id], 1)
    )
    words = pd.DataFrame(
        {
            "song_id": line.song_id,
            "line": line.line,
            "word": n,
            "text": word,
            "spelling": USUAL.get(word, word.lower()),
            "guessed": False,
            "ad_lib": False,
        }
        for line in lines.itertuples()
        for n, word in enumerate(line.text.split(), 1)
    )
    return songs.astype({"track": "Int64", "seconds": "Int64"}), lines, words


def titles(index, query, scope="songs"):
    search = Search(index)
    return [search.songs[song]["title"] for song, _ in search.rank(query, scope)]


@pytest.mark.parametrize(
    ("typed", "words"),
    [
        ("mom's spaghetti", "moms spaghetti"),
        ("moms spaghetti", "moms spaghetti"),
        ("'Cause I'm runnin'!", "because im running"),
        ("cuz im running", "because im running"),
        ("kill 'em all", "kill them all"),
        ("hey Em, yo' turn, yo", "hey em your turn yo"),
        ("'97 Bonnie & Clyde", "ninety seven bonnie and clyde"),
        ("97 bonnie and clyde", "ninety seven bonnie and clyde"),
    ],
)
def test_ways_to_write_a_word_count_as_one(typed, words):
    _, _, printed = make_corpus({"a": ["yo"]})
    assert tokens(typed, learn_spellings(printed)) == words.split()


def test_a_censored_word_does_not_change_the_letter_it_starts_with():
    _, _, words = make_corpus({"a": ["a** a** a"]})
    found, spellings = split_words(words)
    assert found["token"].tolist() == ["ass", "ass", "a"]
    assert tokens("a", spellings) == ["a"]


def test_a_line_typed_as_it_is_printed_gives_the_words_of_the_index():
    _, lines, words = make_corpus({"a": ["'Cause Runnin' 99 '", "Zoë's rock-n-roll & O'Neal"]})
    found, spellings = split_words(words)
    assert found["token"].tolist() == tokens(" ".join(lines["text"]), spellings)


def test_places_are_blocks_of_about_eight_lines():
    _, lines, _ = make_corpus({"short": ["x"] * 3, "long": ["x"] * 19})
    lines.loc[lines["line"] == 1, "start"] = float("nan")
    blocks = find_blocks(lines).drop_duplicates(["song_id", "first"])
    assert blocks[["song_id", "first", "last", "start"]].values.tolist() == [
        ["short", 1, 3, 20.0],
        ["long", 1, 8, 20.0],
        ["long", 9, 19, 90.0],
    ]


@pytest.fixture
def letters():
    """Songs with so few different words that any two of them are often side by side."""
    rng = random.Random(1)
    texts = {id: [" ".join(rng.choices("abcdefgh", k=6)) for _ in range(20)] for id in "xyz"}
    return make_corpus(texts)


def test_an_index_gives_at_most_three_words_in_a_row(letters):
    index = build_index(*letters)
    check_index(index, letters[2])
    assert index["bigrams"]
    for pair in pairwise(split_words(letters[2])[0]["token"][:5]):
        key = ",".join(str(index["vocab"].index(word)) for word in pair)
        index["bigrams"].setdefault(key, [1]).extend((0, 1))
    with pytest.raises(ValueError, match="words in a row can be read from x"):
        check_index(index, letters[2])


def test_an_index_does_not_say_which_line_a_word_is_on(letters):
    index = build_index(*letters)
    index["postings"][0][0][2][0] = 2
    with pytest.raises(ValueError, match="more exact than a block"):
        check_index(index, letters[2])


def test_words_side_by_side_beat_the_same_words_apart():
    index = build_index(*make_corpus({"apart": ["red green blue"], "near": ["green red blue"]}))
    assert titles(index, "red blue") == ["Song near", "Song apart"]
    assert titles(index, "Red, BLUE purple?") == ["Song near", "Song apart"]
    assert titles(index, "purple") == []


def test_a_rare_word_beats_a_common_one():
    texts = {id: ["the lazy dog"] for id in "abcdefgh"} | {"rare": ["zebra in stripes"]}
    assert titles(build_index(*make_corpus(texts)), "the zebra")[0] == "Song rare"


def test_the_search_finds_the_block_with_the_most_of_the_query():
    texts = {"a": ["red"] + ["x"] * 8 + ["red blue"] + ["x"] * 9 + ["blue"] + ["x"] * 4}
    search = Search(build_index(*make_corpus(texts)))
    assert search.locate("red blue", 0) == [9, 1, 90.0, 16]
    assert search.locate("green", 0) is None


def test_scopes_keep_skits_and_guest_verses_apart():
    facts = {"skit": {"is_skit": True}, "guest": {"tier": 3}}
    index = build_index(*make_corpus({"own": ["hey"], "skit": ["hey"], "guest": ["hey"]}, facts))
    assert titles(index, "hey", "songs") == ["Song own", "Song guest"]
    assert titles(index, "hey", "skits") == ["Song skit"]
    assert titles(index, "hey", "tier1") == ["Song own"]
    assert titles(index, "hey", "tier3") == ["Song guest"]
    assert len(titles(index, "hey", "all")) == 3


def test_a_song_links_once_to_each_player_and_to_its_credits():
    links = [f"https://open.spotify.com/track/{n}" for n in (1, 2)] + ["https://music.apple.com/9"]
    index = build_index(*make_corpus({"a": ["hey"]}, {"a": {"links": links}}))
    assert [(link["label"], link["url"]) for link in index["docs"][0]["links"]] == [
        ("Spotify", links[0]),
        ("Apple Music", links[2]),
        ("MusicBrainz", "https://musicbrainz.org/recording/123"),
    ]


def test_cards_show_words_that_only_one_song_has_and_its_title_lacks():
    texts = {
        "salsa": ["zebra one", "zebra two", "zebra three", "salsa one", "salsa two", "salsa three"],
        "b": ["both one", "both two", "both three", "echo", "echo", "echo"],
        "c": ["both"],
    }
    songs, lines, words = make_corpus(texts)
    cards = build_insights(build_index(songs, lines, words), songs, lines, words, locked=False)
    assert [(card["word"], card["title"], card["tf"]) for card in cards["pinpoint_words"]] == [
        ("zebra", "Song salsa", 3)
    ]


def test_cards_put_a_known_phrase_first_and_count_what_its_words_say_alone():
    texts = {"a": ["moms spaghetti"], "b": ["moms"], "c": ["spaghetti"], "d": ["hey"]}
    songs, lines, words = make_corpus(texts)
    cards = build_insights(build_index(songs, lines, words), songs, lines, words, locked=False)
    card = cards["signature_phrases"][0]
    assert (card["phrase"], card["title"]) == ("moms spaghetti", "Song a")
    # One of four songs is 2 bits. Each word alone leaves two songs open, so it gives 1.
    assert (card["info_gain_bits"], card["synergy_bits"]) == (2, 1)


def test_albums_and_years_are_compared_once_the_beliefs_are_locked():
    texts = {f"sea{n}": ["ocean waves"] for n in range(5)}
    texts |= {f"land{n}": ["mountain waves"] for n in range(5)}
    texts["sea0"].append("dada")
    texts["sea2"].append("hey dada")
    facts = {id: {"album": id[:-1], "year": 1997 + int(id[-1])} for id in texts}
    songs, lines, words = make_corpus(texts, facts)
    index = build_index(songs, lines, words)
    before, after = (build_insights(index, songs, lines, words, locked) for locked in (False, True))
    assert set(after) - set(before) == {"album_signatures", "cross_era_echoes"}
    words = {album["album"]: album["terms"][0]["word"] for album in after["album_signatures"]}
    assert words == {"sea": "ocean", "land": "mountain"}
    (echo,) = after["cross_era_echoes"]
    assert (echo["query"], echo["song_count"], echo["year_span"]) == ("dada", 2, 2)


def test_the_files_for_the_page_are_plain_json(letters, tmp_path):
    songs, lines, words = letters
    songs.loc[0, ["track", "seconds"]] = pd.NA
    skit, line, word = make_corpus({"skit": ["hello there"]}, {"skit": {"is_skit": True}})
    tables = [pd.concat(both) for both in ((songs, skit), (lines, line), (words, word))]
    save_files(*tables, tmp_path)
    index = json.loads((tmp_path / "stan_web_index.json").read_text())
    assert index["docs"][0]["track"] is None and index["docs"][1]["seconds"] == 200
    assert json.loads((tmp_path / "stan_ir_insights.json").read_text())["idf_shift"]
