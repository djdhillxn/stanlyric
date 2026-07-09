#!/usr/bin/env python3
"""Build Leiden communities from Cohere song embeddings."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.embedding_communities import (
    EmbeddingKNNGraphConfig,
    LeidenCommunityConfig,
    build_igraph,
    build_knn_edge_frame,
    community_graph_edge_frame,
    community_summary_frame,
    load_embedding_artifacts,
    membership_frame,
    prepare_embedding_matrix,
    run_leiden_communities,
    save_embedding_community_artifacts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedding-dir", default="data/processed/cohere_embeddings")
    parser.add_argument("--output-dir", default="outputs/embedding_communities")
    parser.add_argument("--neighbors", type=int, default=30)
    parser.add_argument("--metric", default="cosine")
    parser.add_argument(
        "--symmetrize",
        choices=["mutual", "union"],
        default="mutual",
        help="Use mutual kNN for cleaner edges, or union kNN for denser connectivity.",
    )
    parser.add_argument("--min-similarity", type=float, default=0.0)
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--resolution", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-iterations", type=int, default=-1)
    parser.add_argument(
        "--partition",
        choices=["rb_configuration", "modularity"],
        default="rb_configuration",
    )
    parser.add_argument("--top-songs-per-community", type=int, default=8)
    parser.add_argument("--top-artists-per-community", type=int, default=8)
    parser.add_argument(
        "--write-song-graphml",
        action="store_true",
        help="Also write full song-level GraphML. This can be large.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    embedding_dir = Path(args.embedding_dir)
    output_dir = Path(args.output_dir)
    knn_config = EmbeddingKNNGraphConfig(
        n_neighbors=args.neighbors,
        metric=args.metric,
        symmetrize=args.symmetrize,
        min_similarity=args.min_similarity,
        normalize_vectors=not args.no_normalize,
        n_jobs=args.n_jobs,
    )
    leiden_config = LeidenCommunityConfig(
        resolution=args.resolution,
        random_state=args.seed,
        n_iterations=args.n_iterations,
        partition=args.partition,
    )

    print(f"Loading embeddings from {embedding_dir}")
    index, embeddings, embedding_manifest = load_embedding_artifacts(embedding_dir)
    print(
        f"Embedding matrix: {embeddings.shape[0]:,} songs x "
        f"{embeddings.shape[1]:,} dimensions"
    )

    print("Preparing embedding matrix")
    matrix = prepare_embedding_matrix(embeddings, knn_config)

    print(
        f"Building {knn_config.symmetrize} kNN graph with "
        f"k={knn_config.n_neighbors}, metric={knn_config.metric}"
    )
    edges = build_knn_edge_frame(matrix, index, knn_config)
    print(f"Song graph edges: {len(edges):,}")

    graph = build_igraph(index, edges)
    print(
        f"Running Leiden: partition={leiden_config.partition}, "
        f"resolution={leiden_config.resolution}, seed={leiden_config.random_state}"
    )
    membership, graph_metrics = run_leiden_communities(graph, leiden_config)
    print(
        f"Found {graph_metrics['n_communities']:,} communities; "
        f"modularity={graph_metrics['modularity']:.4f}; "
        f"quality={graph_metrics['quality']:.4f}"
    )

    song_membership = membership_frame(index, membership)
    summary = community_summary_frame(
        song_membership,
        edges,
        matrix,
        top_songs=args.top_songs_per_community,
        top_artists=args.top_artists_per_community,
    )
    community_edges = community_graph_edge_frame(song_membership, edges)
    paths = save_embedding_community_artifacts(
        output_dir,
        edges=edges,
        membership=song_membership,
        summary=summary,
        community_edges=community_edges,
        graph_metrics=graph_metrics,
        knn_config=knn_config,
        leiden_config=leiden_config,
        embedding_dir=embedding_dir,
        embedding_manifest=embedding_manifest,
        write_song_graphml=args.write_song_graphml,
    )

    print("\nLargest communities:")
    print(
        summary[
            [
                "community_rank",
                "community_id",
                "community_size",
                "mean_internal_weight",
                "top_artists",
                "representative_songs",
            ]
        ]
        .head(12)
        .to_string(index=False)
    )
    print("\nArtifacts:")
    for name, path in paths.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
