import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.community_interpretability import (
    CommunityInterpretabilityConfig,
    binary_log_odds_z,
    community_term_frame,
    graph_metrics_and_boundaries,
    select_diverse_term_positions,
    stratified_sample_indices,
)


def test_binary_community_terms_use_song_prevalence_not_repetition():
    matrix = csr_matrix(
        np.array(
            [
                [1, 1, 0],
                [1, 0, 1],
                [0, 1, 0],
                [0, 1, 1],
            ],
            dtype=np.int32,
        )
    )
    labels = np.array([0, 0, 1, 1], dtype=np.int32)
    order = pd.DataFrame({"community_id": [0, 1], "community_rank": [1, 2]})
    config = CommunityInterpretabilityConfig(
        top_terms=3,
        min_term_song_count=1,
        min_community_prevalence=0.0,
    )

    terms = community_term_frame(
        matrix,
        np.array(["fire", "water", "night"]),
        labels,
        order,
        config,
    )

    fire = terms[(terms["community_id"] == 0) & (terms["term"] == "fire")].iloc[0]
    assert int(fire["song_count"]) == 2
    assert float(fire["song_prevalence"]) == 1.0


def test_repeated_token_bigram_is_not_used_as_a_label():
    matrix = csr_matrix(
        np.array(
            [
                [1, 1],
                [1, 1],
                [0, 0],
                [0, 0],
            ],
            dtype=np.int32,
        )
    )
    labels = np.array([0, 0, 1, 1], dtype=np.int32)
    order = pd.DataFrame({"community_id": [0, 1], "community_rank": [1, 2]})
    config = CommunityInterpretabilityConfig(
        top_terms=2,
        min_term_song_count=1,
        min_community_prevalence=0.0,
    )

    terms = community_term_frame(
        matrix,
        np.array(["cold", "cold cold"]),
        labels,
        order,
        config,
    )

    assert "cold" in set(terms["term"])
    assert "cold cold" not in set(terms["term"])


def test_graph_metrics_identify_external_boundary_song():
    aligned = pd.DataFrame(
        {
            "doc_id": ["a", "b", "c", "d"],
            "title": ["A", "B", "C", "D"],
            "artist": ["X", "X", "Y", "Y"],
            "community_id": [0, 0, 1, 1],
        }
    )
    edges = pd.DataFrame(
        {
            "source_row": [0, 2, 1],
            "target_row": [1, 3, 2],
            "weight": [1.0, 1.0, 0.5],
        }
    )
    order = pd.DataFrame({"community_id": [0, 1], "community_rank": [1, 2]})

    metrics, boundaries = graph_metrics_and_boundaries(
        aligned,
        edges,
        np.arange(4, dtype=np.int32),
        order,
        CommunityInterpretabilityConfig(boundary_songs=2),
    )

    assert metrics["conductance"].between(0.0, 1.0).all()
    assert set(boundaries["doc_id"]) == {"b", "c"}
    assert boundaries["external_strength_ratio"].gt(0).all()


def test_stratified_sample_includes_every_community():
    labels = np.array([0] * 20 + [1] * 10 + [2] * 5)
    indices = stratified_sample_indices(
        labels,
        sample_size=15,
        min_per_group=3,
        random_state=42,
    )

    sampled_labels, counts = np.unique(labels[indices], return_counts=True)
    assert sampled_labels.tolist() == [0, 1, 2]
    assert (counts >= 3).all()
    assert len(indices) == 15


def test_diverse_terms_suppress_duplicate_token_sets():
    terms = np.array(["love love", "love", "love song", "heart"])
    positions = select_diverse_term_positions(terms, max_terms=3)

    assert positions == [0, 2, 3]


def test_binary_log_odds_favors_cluster_specific_term():
    scores = binary_log_odds_z(
        community_counts=np.array([8.0, 2.0]),
        community_size=10,
        corpus_counts=np.array([10.0, 20.0]),
        corpus_size=100,
    )

    assert scores[0] > 0
    assert scores[0] > scores[1]
