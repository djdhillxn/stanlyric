import numpy as np
import pandas as pd

from src.topic_modeling import (
    NMFSearchConfig,
    TfidfFeatureConfig,
    build_tfidf_features,
    document_topic_frame,
    evaluate_nmf_models,
    matched_topic_similarity,
    representative_songs_frame,
    select_topic_count,
)


def _toy_corpus():
    themes = [
        ("Ocean", "waves ocean tide sailing shore blue water"),
        ("City", "city street traffic building downtown neon"),
        ("Heart", "heart romance kiss forever darling devotion"),
    ]
    rows = []
    for theme, words in themes:
        for index in range(5):
            rows.append(
                {
                    "doc_id": f"{theme.lower()}-{index}",
                    "title": f"{theme} Song {index}",
                    "artist": f"{theme} Artist",
                    "lyrics": f"{words} {words} melody number{index}",
                }
            )
    return pd.DataFrame(rows)


def test_tfidf_and_nmf_search_produce_interpretable_metrics():
    corpus = _toy_corpus()
    vectorizer, matrix = build_tfidf_features(
        corpus["lyrics"],
        TfidfFeatureConfig(
            min_df=1,
            max_df=1.0,
            max_features=200,
            ngram_range=(1, 1),
        ),
    )
    config = NMFSearchConfig(
        topic_counts=(2, 3),
        random_seeds=(1, 2),
        top_n_terms=4,
        max_iter=200,
    )

    result = evaluate_nmf_models(
        matrix,
        vectorizer.get_feature_names_out(),
        config,
    )

    assert set(result.summary["n_topics"]) == {2, 3}
    assert result.run_metrics["coherence_npmi"].between(-1.0, 1.0).all()
    assert result.summary["topic_diversity_mean"].between(0.0, 1.0).all()
    assert result.summary["topic_stability"].between(0.0, 1.0).all()
    assert select_topic_count(result.summary) in {2, 3}
    assert not result.topic_terms.empty


def test_topic_similarity_and_profile_frames():
    first = np.array([[1.0, 0.0], [0.0, 1.0]])
    permuted = np.array([[0.0, 2.0], [3.0, 0.0]])

    assert matched_topic_similarity(first, permuted) == 1.0

    corpus = _toy_corpus().iloc[:3].copy()
    document_topics = np.array(
        [
            [0.8, 0.2],
            [0.1, 0.9],
            [0.6, 0.4],
        ]
    )
    profiles = document_topic_frame(corpus, document_topics, top_n=2)
    representatives = representative_songs_frame(corpus, document_topics, top_n=2)

    assert profiles.loc[0, "topic_1_id"] == 0
    assert profiles.loc[1, "topic_1_id"] == 1
    assert len(representatives) == 4
