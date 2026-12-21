import math

import numpy as np
import pandas as pd

from src.hierarchical_communities import (
    CPMHierarchyConfig,
    aggregate_partition_graph,
    aligned_assignment_stability,
    assert_strict_hierarchy,
    build_song_hierarchy_membership,
    relabel_by_size,
    score_middle_partition_candidates,
    score_region_partition_candidates,
    select_middle_partition,
    summarize_resolution_stability,
    variation_of_information,
)


def test_variation_of_information_is_label_permutation_invariant():
    left = np.array([0, 0, 1, 1, 2, 2])
    right = np.array([2, 2, 0, 0, 1, 1])

    assert math.isclose(variation_of_information(left, right), 0.0, abs_tol=1e-12)


def test_variation_of_information_detects_different_partitions():
    left = np.array([0, 0, 0, 1, 1, 1])
    right = np.array([0, 1, 0, 1, 0, 1])

    assert variation_of_information(left, right) > 0


def test_assignment_stability_aligns_permuted_labels():
    reference = np.array([0, 0, 1, 1])
    alternatives = [
        np.array([4, 4, 2, 2]),
        np.array([4, 4, 2, 4]),
    ]

    stability = aligned_assignment_stability(reference, alternatives)

    assert stability[:3].tolist() == [1.0, 1.0, 1.0]
    assert float(stability[3]) == 0.5


def test_resolution_stability_selects_medoid_seed():
    runs = pd.DataFrame(
        [
            {
                "resolution": 0.1,
                "seed": seed,
                "n_communities": 2,
                "quality": 1.0,
                "modularity": 0.4,
                "largest_community_size": 3,
                "largest_community_share": 0.5,
                "median_community_size": 3.0,
                "smallest_community_size": 3,
                "small_community_count": 0,
                "small_song_share": 0.0,
            }
            for seed in (11, 42, 71)
        ]
    )
    memberships = {
        (0.1, 11): np.array([0, 0, 0, 1, 1, 1]),
        (0.1, 42): np.array([0, 0, 0, 1, 1, 1]),
        (0.1, 71): np.array([0, 0, 1, 1, 1, 0]),
    }

    stability = summarize_resolution_stability(runs, memberships)

    assert int(stability.iloc[0]["medoid_seed"]) == 11
    assert float(stability.iloc[0]["median_seed_ari"]) < 1


def test_relabel_by_size_is_deterministic():
    labels = np.array([7, 7, 2, 2, 2, 9])

    relabeled, order = relabel_by_size(labels)

    assert relabeled.tolist() == [1, 1, 0, 0, 0, 2]
    assert order["old_id"].tolist() == [2, 7, 9]


def test_aggregate_partition_graph_preserves_cross_group_weight():
    edges = pd.DataFrame(
        {
            "source_row": [0, 1, 0, 2],
            "target_row": [1, 2, 2, 3],
            "weight": [1.0, 0.4, 0.6, 1.0],
        }
    )
    labels = np.array([0, 0, 1, 1])

    graph, node_sizes, aggregate_edges = aggregate_partition_graph(edges, labels)

    assert graph.vcount() == 2
    assert node_sizes.tolist() == [2, 2]
    assert len(aggregate_edges) == 1
    assert math.isclose(float(aggregate_edges.iloc[0]["weight"]), 1.0)


def test_song_membership_enforces_strict_nesting():
    index = pd.DataFrame(
        {
            "doc_id": ["a", "b", "c", "d"],
            "title": ["A", "B", "C", "D"],
            "artist": ["X", "X", "Y", "Y"],
        }
    )
    membership = build_song_hierarchy_membership(
        index,
        region_labels=np.array([0, 0, 1, 1]),
        middle_labels=np.array([0, 0, 1, 1]),
        neighborhood_labels=np.array([0, 1, 2, 2]),
    )

    assert_strict_hierarchy(membership)
    assert membership["neighborhood_rank_within_community"].tolist() == [1, 2, 1, 1]


def test_strict_hierarchy_rejects_cross_parent_child():
    membership = pd.DataFrame(
        {
            "region_id": [0, 1],
            "community_id": [0, 0],
            "neighborhood_id": [0, 0],
        }
    )

    try:
        assert_strict_hierarchy(membership)
    except ValueError as exc:
        assert "multiple regions" in str(exc)
    else:
        raise AssertionError("Cross-parent community should have been rejected.")


def test_middle_selection_uses_stability_not_exact_count():
    stability = pd.DataFrame(
        {
            "resolution": [0.0003, 0.0004],
            "medoid_seed": [11, 11],
            "median_seed_ari": [0.88, 0.96],
            "median_seed_nvi": [0.05, 0.02],
            "adjacent_resolution_ari": [0.82, 0.82],
            "largest_community_share": [0.10, 0.08],
            "small_song_share": [0.0, 0.0],
            "n_communities": [75, 128],
        }
    )

    selected = select_middle_partition(stability, CPMHierarchyConfig())

    assert math.isclose(float(selected["resolution"]), 0.0004)


def test_middle_selection_prefers_simpler_near_optimal_partition():
    stability = pd.DataFrame(
        {
            "resolution": [0.0004, 0.0005],
            "medoid_seed": [11, 11],
            "median_seed_ari": [0.70, 0.71],
            "median_seed_nvi": [0.10, 0.09],
            "adjacent_resolution_ari": [0.70, 0.71],
            "largest_community_share": [0.08, 0.07],
            "small_song_share": [0.0, 0.0],
            "n_communities": [110, 150],
        }
    )

    selected = select_middle_partition(stability, CPMHierarchyConfig())

    assert math.isclose(float(selected["resolution"]), 0.0004)


def test_middle_candidate_table_preserves_selection_rationale():
    stability = pd.DataFrame(
        {
            "resolution": [0.0004, 0.0005],
            "medoid_seed": [11, 42],
            "median_seed_ari": [0.70, 0.71],
            "adjacent_resolution_ari": [0.70, 0.71],
            "largest_community_share": [0.08, 0.07],
            "small_song_share": [0.0, 0.0],
            "n_communities": [110, 150],
        }
    )

    candidates = score_middle_partition_candidates(stability)

    assert candidates["eligible"].all()
    assert candidates["near_optimal"].all()
    assert not candidates["selected"].any()


def test_region_candidate_table_applies_song_balance_gate():
    stability = pd.DataFrame(
        {
            "resolution": [0.0001, 0.0002],
            "median_seed_ari": [0.99, 0.90],
            "adjacent_resolution_ari": [0.95, 0.85],
            "largest_region_song_share": [0.60, 0.35],
            "n_communities": [12, 20],
        }
    )

    candidates = score_region_partition_candidates(stability)

    assert candidates["eligible"].tolist() == [False, True]
