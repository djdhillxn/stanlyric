from pathlib import Path

import pandas as pd

from src.data import CorpusConfig, load_corpus, prepare_corpus, save_corpus
from src.evaluation import EvalConfig, RetrievalEvaluator
from src.search import StanLyricSearchEngine


def test_bm25_retrieves_obvious_match():
    raw = pd.DataFrame(
        [
            {
                "title": "Song A",
                "artist": "Artist A",
                "lyrics": "alpha beta gamma delta epsilon zeta eta theta",
            },
            {
                "title": "Song B",
                "artist": "Artist B",
                "lyrics": "sun moon stars river mountain valley forest ocean",
            },
        ]
    )
    corpus = prepare_corpus(raw, CorpusConfig(min_lyric_chars=1))
    engine = StanLyricSearchEngine(corpus)
    results = engine.search("alpha gamma epsilon", top_k=2)
    assert results.iloc[0]["title"] == "Song A"


def test_synthetic_evaluation_runs():
    raw = pd.DataFrame(
        [
            {
                "title": "Song A",
                "artist": "Artist A",
                "lyrics": "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu",
            },
            {
                "title": "Song B",
                "artist": "Artist B",
                "lyrics": (
                    "sun moon stars river mountain valley forest ocean cloud wind rain thunder"
                ),
            },
        ]
    )
    corpus = prepare_corpus(raw, CorpusConfig(min_lyric_chars=1))
    engine = StanLyricSearchEngine(corpus)
    evaluator = RetrievalEvaluator(engine)
    metrics, details, queries = evaluator.evaluate_synthetic(
        EvalConfig(n_queries=2, top_k=2, random_state=0)
    )
    assert len(metrics) == 1
    assert len(details) == len(queries)
    assert "hit@1" in metrics.columns


def test_corpus_parquet_round_trip(tmp_path):
    raw = pd.DataFrame(
        [
            {
                "title": "Song A",
                "artist": "Artist A",
                "lyrics": "alpha beta gamma delta epsilon zeta eta theta",
            }
        ]
    )
    corpus = prepare_corpus(raw, CorpusConfig(min_lyric_chars=1))
    path = save_corpus(corpus, tmp_path / "corpus.parquet")

    loaded = load_corpus(path)

    pd.testing.assert_frame_equal(loaded, corpus)


def test_prepare_corpus_handles_wide_song_columns():
    raw = pd.DataFrame(
        {
            "Song A --- Artist A --- abc123": [
                ["alpha", "gamma"],
                "alpha beta gamma delta epsilon zeta eta theta",
            ],
            "Song B --- Artist B --- def456": [
                ["moon", "river"],
                "sun moon stars river mountain valley forest ocean",
            ],
        },
        index=["keywords", "lyrics"],
    )

    corpus = prepare_corpus(raw, CorpusConfig(min_lyric_chars=1))

    assert corpus.shape == (2, 6)
    assert corpus.iloc[0]["title"] == "Song A"
    assert corpus.iloc[0]["artist"] == "Artist A"
    assert corpus.iloc[0]["source"] == "abc123"
    assert corpus.iloc[1]["lyrics"].startswith("sun moon stars")
