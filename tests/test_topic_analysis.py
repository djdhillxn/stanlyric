import numpy as np
import pandas as pd

from src.topic_analysis import (
    artist_topic_exemplars,
    artist_topic_profile,
    normalize_topic_weights,
    song_topic_profile,
    topic_overview_frame,
)


def _fixtures():
    corpus = pd.DataFrame(
        [
            {"doc_id": "a", "title": "First", "artist": "Artist A"},
            {"doc_id": "b", "title": "Second", "artist": "Artist A"},
            {"doc_id": "c", "title": "Third", "artist": "Artist B"},
        ]
    )
    raw = np.array(
        [
            [3.0, 1.0, 0.0],
            [1.0, 3.0, 0.0],
            [0.0, 1.0, 3.0],
        ],
        dtype=np.float32,
    )
    terms = pd.DataFrame(
        {
            "topic_id": [0, 1, 2],
            "top_terms": ["ocean, tide", "city, street", "heart, love"],
        }
    )
    return corpus, raw, normalize_topic_weights(raw), terms


def test_song_profile_is_a_complete_percentage_distribution():
    corpus, raw, normalized, terms = _fixtures()

    summary, profile = song_topic_profile(
        corpus,
        raw,
        normalized,
        terms,
        title="First",
        artist="Artist A",
    )

    assert np.isclose(profile["topic_percent"].sum(), 100.0)
    assert profile.iloc[0]["topic_id"] == 0
    assert summary["dominant_topic_percent"] == 75.0
    assert len(profile) == 3


def test_topic_and_artist_profiles_include_prevalence_lift_and_examples():
    corpus, _, normalized, terms = _fixtures()

    overview = topic_overview_frame(corpus, normalized, terms, top_songs=2)
    summary, profile = artist_topic_profile(
        corpus,
        normalized,
        terms,
        artist="Artist A",
    )
    examples = artist_topic_exemplars(
        corpus,
        normalized,
        artist="Artist A",
        topic_ids=profile.head(2)["topic_id"].tolist(),
        top_n=1,
    )

    assert set(overview["topic_id"]) == {0, 1, 2}
    assert np.isclose(overview["corpus_mean_percent"].sum(), 100.0)
    assert summary["song_count"] == 2
    assert np.isclose(profile["artist_mean_percent"].sum(), 100.0)
    assert profile.iloc[0]["artist_mean_percent"] == 50.0
    assert (profile["lift_vs_corpus"] >= 0).all()
    assert len(examples) == 2
