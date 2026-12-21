import numpy as np
import pandas as pd

from src.cohere_embeddings import write_embedding_part
from src.embedding_communities import (
    EmbeddingKNNGraphConfig,
    build_knn_edge_frame,
    community_graph_edge_frame,
    community_summary_frame,
    load_completed_embedding_parts,
    membership_frame,
    prepare_embedding_matrix,
)


def _toy_index():
    return pd.DataFrame(
        {
            "doc_id": ["song_0", "song_1", "song_2", "song_3"],
            "title": ["North A", "North B", "South A", "South B"],
            "artist": ["Artist N", "Artist N", "Artist S", "Artist S"],
        }
    )


def test_knn_edges_support_mutual_similarity_graph():
    embeddings = np.array(
        [
            [1.0, 0.0],
            [0.95, 0.05],
            [-1.0, 0.0],
            [-0.95, -0.05],
        ],
        dtype=np.float32,
    )
    matrix = prepare_embedding_matrix(
        embeddings,
        EmbeddingKNNGraphConfig(n_neighbors=1),
    )
    edges = build_knn_edge_frame(
        matrix,
        _toy_index(),
        EmbeddingKNNGraphConfig(n_neighbors=1, symmetrize="mutual"),
    )

    assert len(edges) == 2
    assert set(map(tuple, edges[["source_doc_id", "target_doc_id"]].to_numpy())) == {
        ("song_0", "song_1"),
        ("song_2", "song_3"),
    }
    assert edges["weight"].between(0.99, 1.0).all()
    assert (edges["directed_edge_count"] == 2).all()


def test_membership_summary_and_community_edges():
    index = _toy_index()
    membership = membership_frame(index, np.array([0, 0, 1, 1], dtype=np.int32))
    embeddings = prepare_embedding_matrix(
        np.array(
            [
                [1.0, 0.0],
                [0.95, 0.05],
                [-1.0, 0.0],
                [-0.95, -0.05],
            ],
            dtype=np.float32,
        )
    )
    edges = pd.DataFrame(
        {
            "source_row": [0, 2, 1],
            "target_row": [1, 3, 2],
            "source_doc_id": ["song_0", "song_2", "song_1"],
            "target_doc_id": ["song_1", "song_3", "song_2"],
            "weight": [0.99, 0.98, 0.2],
            "max_similarity": [0.99, 0.98, 0.2],
            "min_distance": [0.01, 0.02, 0.8],
            "directed_edge_count": [2, 2, 1],
        }
    )

    summary = community_summary_frame(membership, edges, embeddings, top_songs=1)
    community_edges = community_graph_edge_frame(membership, edges)

    assert set(summary["community_size"]) == {2}
    assert summary["representative_songs"].str.contains("Artist").all()
    assert len(community_edges) == 1
    assert int(community_edges.loc[0, "edge_count"]) == 1


def test_load_completed_embedding_parts_limits_parts_and_rows(tmp_path):
    first_metadata = _toy_index().iloc[:3].copy()
    second_metadata = _toy_index().iloc[3:].copy()
    first_embeddings = np.arange(12, dtype=np.float32).reshape(3, 4)
    second_embeddings = np.arange(4, dtype=np.float32).reshape(1, 4)
    write_embedding_part(tmp_path, 0, first_metadata, first_embeddings)
    write_embedding_part(tmp_path, 1, second_metadata, second_embeddings)

    index, embeddings, manifest = load_completed_embedding_parts(
        tmp_path,
        max_parts=2,
        max_rows=3,
    )

    assert manifest is None
    assert index["doc_id"].tolist() == ["song_0", "song_1", "song_2"]
    assert index["embedding_global_row"].tolist() == [0, 1, 2]
    np.testing.assert_array_equal(embeddings, first_embeddings)
