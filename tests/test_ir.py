"""Checks on lyric query normalization, phrase-aware BM25, line locators, and lyric-free export."""

import pandas as pd
import pytest

from stan.ir.bm25 import StanBM25Index, clean_streaming_links
from stan.ir.export import assert_no_lyric_leakage, build_web_index_payload
from stan.ir.insights import build_ir_insights
from stan.ir.normalize import build_aliases, normalize_query


def _mini_corpus():
    songs = pd.DataFrame(
        [
            {
                "song_id": "ost/lose",
                "title": "Lose Yourself",
                "artist": "Eminem",
                "guests": [],
                "album": "8 Mile",
                "disc": 1,
                "track": 1,
                "release_date": "2002-10-28",
                "year": 2002,
                "tier": 2,
                "is_skit": False,
                "seconds": 326,
                "recording_id": "rec-lose",
                "producers": ["Eminem", "Jeff Bass"],
                "links": [
                    "https://open.spotify.com/track/aaa",
                    "https://open.spotify.com/track/bbb",
                    "https://music.apple.com/us/song/111",
                ],
            },
            {
                "song_id": "bme/loud",
                "title": "Loud Echo",
                "artist": "Bad Meets Evil",
                "guests": [],
                "album": "Hell: The Sequel",
                "disc": 1,
                "track": 7,
                "release_date": "2011-06-14",
                "year": 2011,
                "tier": 2,
                "is_skit": False,
                "seconds": 280,
                "recording_id": "rec-loud",
                "producers": ["Mr. Porter"],
                "links": [],
            },
            {
                "song_id": "mmlp/letter",
                "title": "Dear Fan",
                "artist": "Eminem",
                "guests": ["Dido"],
                "album": "The Marshall Mathers LP",
                "disc": 1,
                "track": 3,
                "release_date": "2000-05-23",
                "year": 2000,
                "tier": 1,
                "is_skit": False,
                "seconds": 400,
                "recording_id": "rec-fan",
                "producers": ["The 45 King"],
                "links": [],
            },
            {
                "song_id": "guest/dre",
                "title": "West Coast",
                "artist": "Dr. Dre",
                "guests": ["Eminem"],
                "album": "2001",
                "disc": 1,
                "track": 10,
                "release_date": "1999-11-16",
                "year": 1999,
                "tier": 3,
                "is_skit": False,
                "seconds": 222,
                "recording_id": "rec-dre",
                "producers": ["Dr. Dre"],
                "links": [],
            },
            {
                "song_id": "mmlp/psa",
                "title": "Opening PSA",
                "artist": "Eminem",
                "guests": [],
                "album": "The Marshall Mathers LP",
                "disc": 1,
                "track": 1,
                "release_date": "2000-05-23",
                "year": 2000,
                "tier": 1,
                "is_skit": True,
                "seconds": 25,
                "recording_id": "rec-psa",
                "producers": [],
                "links": [],
            },
        ]
    )

    raw_song_lines = {
        "ost/lose": [
            (1, 1, 12.0, False, [("palms", "palms"), ("sweaty", "sweaty"), ("heavy", "heavy")]),
            (
                2,
                2,
                45.2,
                False,
                [("sweater", "sweater"), ("mom's", "mom's"), ("spaghetti", "spaghetti")],
            ),
            (3, 2, 49.0, False, [("nervous", "nervous"), ("calm", "calm"), ("ready", "ready")]),
        ],
        "bme/loud": [
            (1, 1, 10.0, False, [("mom's", "mom's"), ("house", "house"), ("quiet", "quiet")]),
            (2, 2, 55.0, False, [("cold", "cold"), ("plate", "plate"), ("spaghetti", "spaghetti")]),
            (3, 2, 60.0, False, [("nervous", "nervous"), ("shout", "shout"), ("studio", "studio")]),
        ],
        "mmlp/letter": [
            (
                1,
                1,
                29.0,
                False,
                [
                    ("dear", "dear"),
                    ("slim", "slim"),
                    ("still", "still"),
                    ("ain't", "ain't"),
                    ("callin'", "calling"),
                ],
            ),
            (2, 1, 33.5, False, [("salsa", "salsa"), ("dancer", "dancer"), ("window", "window")]),
            (
                3,
                2,
                40.0,
                False,
                [("salsa", "salsa"), ("poster", "poster"), ("basement", "basement")],
            ),
            (4, 2, 44.0, False, [("salsa", "salsa"), ("pencil", "pencil"), ("journal", "journal")]),
        ],
        "guest/dre": [
            (
                1,
                1,
                15.0,
                False,
                [("nowadays", "nowadays"), ("talkin'", "talking"), ("doctor", "doctor")],
            ),
        ],
        "mmlp/psa": [
            (
                1,
                1,
                1.5,
                False,
                [("public", "public"), ("service", "service"), ("announcement", "announcement")],
            ),
        ],
    }

    lyrics_rows, line_rows, word_rows = [], [], []
    for sid, lns in raw_song_lines.items():
        total_w = sum(len(ws) for _, _, _, _, ws in lns)
        lyrics_rows.append(
            {
                "song_id": sid,
                "words": total_w,
                "timed": True,
                "word_timed": False,
                "lrclib_id": 1,
                "versions": 1,
                "agreeing": 1,
            }
        )
        for ln_no, stanza, start, rep, ws in lns:
            line_rows.append(
                {
                    "song_id": sid,
                    "line": ln_no,
                    "stanza": stanza,
                    "heading": None,
                    "named": [],
                    "start": start,
                    "end": start + 3.0,
                    "repeated": rep,
                    "text": " ".join(w[0] for w in ws) + " synthetic unique line marker alpha beta",
                }
            )
            for w_idx, (surf, spell) in enumerate(ws, start=1):
                word_rows.append(
                    {
                        "song_id": sid,
                        "line": ln_no,
                        "word": w_idx,
                        "start": None,
                        "text": surf,
                        "spelling": spell,
                        "sounds": "S",
                        "syllables": 1,
                        "guessed": False,
                        "ad_lib": False,
                    }
                )

    return songs, pd.DataFrame(lyrics_rows), pd.DataFrame(line_rows), pd.DataFrame(word_rows)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("mom's spaghetti", ["moms", "spaghetti"]),
        ("moms spaghetti", ["moms", "spaghetti"]),
        ("'Cause I'm runnin'!", ["because", "im", "running"]),
        ("cuz im running", ["because", "im", "running"]),
        ("kill 'em all", ["kill", "them", "all"]),
        ("hey Em, yo' turn, yo", ["hey", "em", "your", "turn", "yo"]),
        ("'97 Bonnie & Clyde", ["ninety", "seven", "bonnie", "and", "clyde"]),
        ("97 bonnie and clyde", ["ninety", "seven", "bonnie", "and", "clyde"]),
    ],
)
def test_rap_and_standard_spellings_normalize_to_the_same_tokens(query, expected):
    aliases = build_aliases()
    tokens, _ = normalize_query(query, aliases)
    assert tokens == expected


def test_phrase_bigrams_break_ties_and_locate_the_exact_line_and_timestamp():
    songs, lyrics, lines, words = _mini_corpus()
    index = StanBM25Index(songs, lyrics, lines, words)

    out = index.search("mom's spaghetti", top_k=5)
    top, second = out["results"][0], out["results"][1]
    assert top["doc_id"] == "ost/lose"
    assert second["doc_id"] == "bme/loud"
    assert top["phrase_score"] > 0
    assert second["phrase_score"] == 0
    assert top["matched_phrases"] == ["moms spaghetti"]
    assert top["best_line"]["line"] == 2
    assert top["best_line"]["stanza"] == 2
    assert top["best_line"]["start_sec"] == 45.2


def test_explanation_contributions_sum_to_total_bm25_score():
    songs, lyrics, lines, words = _mini_corpus()
    index = StanBM25Index(songs, lyrics, lines, words)

    out = index.search("dear slim still aint calling", top_k=3)
    top = out["results"][0]
    assert top["doc_id"] == "mmlp/letter"
    uni_sum = sum(r["contribution"] for r in top["term_rows"])
    bi_sum = sum(r["contribution"] for r in top["phrase_rows"])
    assert uni_sum == pytest.approx(top["unigram_score"])
    assert bi_sum == pytest.approx(top["phrase_score"])
    assert uni_sum + bi_sum == pytest.approx(top["bm25_score"])


def test_scope_filters_separate_tiers_and_skits():
    songs, lyrics, lines, words = _mini_corpus()
    index = StanBM25Index(songs, lyrics, lines, words)

    assert index.search("public service", scope="all")["results"][0]["doc_id"] == "mmlp/psa"
    assert index.search("public service", scope="songs")["results"] == []
    assert index.search("public service", scope="skits")["results"][0]["doc_id"] == "mmlp/psa"
    assert index.search("nowadays talking", scope="tier3")["results"][0]["doc_id"] == "guest/dre"
    assert index.search("nowadays talking", scope="tier1")["results"] == []


def test_streaming_links_keep_one_per_platform_plus_musicbrainz():
    cleaned = clean_streaming_links(
        [
            "https://open.spotify.com/track/1",
            "https://open.spotify.com/track/2",
            "https://music.apple.com/us/song/9",
        ],
        recording_id="abc-123",
    )
    assert [c["label"] for c in cleaned] == ["Spotify", "Apple Music", "MusicBrainz"]


def test_public_export_blocks_any_lyric_leakage():
    songs, lyrics, lines, words = _mini_corpus()
    index = StanBM25Index(songs, lyrics, lines, words)

    public_payload = build_web_index_payload(index, include_full_lyrics=False, lines_df=lines)
    assert_no_lyric_leakage(public_payload, lines)

    leaked = build_web_index_payload(index, include_full_lyrics=False, lines_df=lines)
    leaked["docs"][0]["snippet"] = "palms sweaty heavy"
    with pytest.raises(ValueError, match="Forbidden lyric keys"):
        assert_no_lyric_leakage(leaked, lines)

    leaked_line = build_web_index_payload(index, include_full_lyrics=False, lines_df=lines)
    leaked_line["docs"][0]["album"] = lines["text"].iloc[0]
    with pytest.raises(ValueError, match="Raw lyric line leaked"):
        assert_no_lyric_leakage(leaked_line, lines)


def test_insights_find_non_title_pinpoint_words():
    songs, lyrics, lines, words = _mini_corpus()
    index = StanBM25Index(songs, lyrics, lines, words)
    insights = build_ir_insights(index, songs, lines, words)
    words_found = [row["word"] for row in insights["pinpoint_words"]]
    assert "salsa" in words_found
