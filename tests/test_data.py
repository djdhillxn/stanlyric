import pandas as pd

from src.data import (
    CorpusCleaningConfig,
    CorpusConfig,
    clean_corpus,
    prepare_corpus,
    score_lyric_quality,
    song_identity_key,
)


def _prepare(rows):
    return prepare_corpus(
        pd.DataFrame(rows),
        CorpusConfig(min_lyric_chars=1, deduplicate_lyrics=False),
    )


def test_song_identity_normalizes_case_punctuation_and_accents():
    assert song_identity_key("What's My Age Again?", "Blink-182") == song_identity_key(
        "WHATS MY AGE AGAIN", "Blink 182"
    )
    assert song_identity_key("Cancion", "Beyonce") == song_identity_key(
        "Canci\u00f3n", "Beyonc\u00e9"
    )


def test_clean_corpus_filters_unknown_metadata_and_deduplicates_song_identity():
    censored = "one shot " * 35 + "*** ????"
    complete = (
        "look if you had one shot or one opportunity\n"
        "to seize everything you ever wanted in one moment\n"
        "would you capture it or just let it slip\n"
    ) * 5
    prepared = _prepare(
        [
            {
                "title": "Lose Yourself",
                "artist": "Eminem",
                "lyrics": censored,
                "source": "short",
            },
            {
                "title": "Lose Yourself",
                "artist": "EMINEM",
                "lyrics": complete,
                "source": "complete",
            },
            {
                "title": "Mystery",
                "artist": "Unknown",
                "lyrics": "unknown artist lyric " * 20,
            },
            {
                "title": "",
                "artist": "Known Artist",
                "lyrics": "missing title lyric " * 20,
            },
        ]
    )

    cleaned, report = clean_corpus(prepared)

    assert len(cleaned) == 1
    assert cleaned.iloc[0]["source"] == "complete"
    assert report.unknown_artist_rows_removed == 1
    assert report.missing_title_rows_removed == 1
    assert report.song_identity_duplicate_groups == 1
    assert report.song_identity_rows_removed == 1
    assert score_lyric_quality(complete) > score_lyric_quality(censored)


def test_exact_lyric_deduplication_uses_consensus_artist_and_clean_title():
    lyrics = "all the lonely people where do they all come from " * 8
    prepared = _prepare(
        [
            {
                "title": "Eleanor Rigby.7",
                "artist": "The Beatles",
                "lyrics": lyrics,
            },
            {
                "title": "Eleanor Rigby",
                "artist": "The Beatles",
                "lyrics": lyrics,
            },
            {
                "title": "Eleanor Rigby",
                "artist": "The Bee Eaters",
                "lyrics": lyrics,
            },
        ]
    )

    cleaned, report = clean_corpus(prepared)

    assert len(cleaned) == 1
    assert cleaned.iloc[0]["artist"] == "The Beatles"
    assert cleaned.iloc[0]["title"] == "Eleanor Rigby"
    assert report.exact_lyric_duplicate_groups == 1
    assert report.exact_lyric_rows_removed == 2


def test_explicit_song_versions_are_preserved_by_default():
    lyrics = "sometimes I feel the fear of uncertainty stinging clear " * 8
    prepared = _prepare(
        [
            {"title": "Drive", "artist": "Incubus", "lyrics": lyrics},
            {"title": "Drive [Acoustic]", "artist": "Incubus", "lyrics": lyrics},
        ]
    )

    cleaned, report = clean_corpus(prepared)

    assert cleaned["title"].tolist() == ["Drive", "Drive [Acoustic]"]
    assert report.exact_lyric_rows_removed == 0

    collapsed, _ = clean_corpus(
        prepared,
        CorpusCleaningConfig(preserve_explicit_versions=False),
    )
    assert len(collapsed) == 1
