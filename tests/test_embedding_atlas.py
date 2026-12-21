from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.embedding_atlas import (
    build_web_atlas_payload,
    mean_neighbor_overlap,
    umap_graph_edge_frame,
)


def test_mean_neighbor_overlap_is_one_for_identical_geometry():
    points = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

    overlap = mean_neighbor_overlap(
        points,
        points,
        n_neighbors=2,
        original_metric="euclidean",
    )

    assert overlap == 1.0


def test_umap_graph_edge_frame_keeps_each_undirected_edge_once():
    graph = csr_matrix(
        np.array(
            [
                [0.0, 0.8, 0.0],
                [0.8, 0.0, 0.4],
                [0.0, 0.4, 0.0],
            ],
            dtype=np.float32,
        )
    )
    model = SimpleNamespace(graph_=graph)
    index = pd.DataFrame({"doc_id": ["a", "b", "c"]})

    edges = umap_graph_edge_frame(model, index)

    assert len(edges) == 2
    assert edges[["source_row", "target_row"]].values.tolist() == [[0, 1], [1, 2]]
    assert edges["source_doc_id"].tolist() == ["a", "b"]
    assert edges["target_doc_id"].tolist() == ["b", "c"]
    assert edges["fuzzy_membership"].tolist() == edges["weight"].tolist()
    assert edges["max_similarity"].isna().all()


def test_web_payload_packs_coordinates_and_neighbors():
    projection = pd.DataFrame(
        {
            "doc_id": ["a", "b", "c"],
            "title": ["Song A", "Song B", "Song C"],
            "artist": ["Artist", "Artist", "Other"],
            "x": [-1.0, 0.0, 1.0],
            "y": [0.0, 0.5, 1.0],
            "z": [1.0, 0.0, -1.0],
            "community_id": [0, 0, 1],
        }
    )
    summary = pd.DataFrame(
        {
            "community_id": [0, 1],
            "community_rank": [1, 2],
            "community_size": [2, 1],
            "top_artists": ["Artist (2)", "Other (1)"],
            "representative_songs": ["Artist - Song A", "Other - Song C"],
        }
    )
    edges = pd.DataFrame(
        {
            "source_row": [0, 1],
            "target_row": [1, 2],
            "weight": [0.9, 0.7],
        }
    )
    diagnostics = {
        "input_dimensions": 1024,
        "projection_config": {
            "metric": "cosine",
            "n_neighbors": 30,
            "min_dist": 0.12,
            "random_state": 42,
        },
        "umap": {"trustworthiness": 0.95, "mean_neighbor_overlap": 0.5},
        "pca": {"cumulative_explained_variance_ratio": 0.2},
    }

    payload = build_web_atlas_payload(
        projection,
        summary,
        edges,
        diagnostics,
        neighbor_count=2,
    )

    assert payload["corpus"]["songs"] == 3
    assert payload["artists"] == ["Artist", "Other"]
    assert len(payload["songs"]["coordinates"]) == 9
    assert len(payload["songs"]["neighbor_indices"]) == 6
    assert payload["songs"]["neighbor_indices"][:2] == [1, -1]
