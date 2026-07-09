#!/usr/bin/env python3
"""Build full-corpus Leiden communities and a static 3D embedding atlas."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from src.embedding_atlas import (
    EmbeddingProjectionConfig,
    build_web_atlas_payload,
    fit_projection_models,
    projection_diagnostics,
    projection_frame,
    save_embedding_atlas_artifacts,
    umap_graph_edge_frame,
)
from src.embedding_communities import (
    EmbeddingKNNGraphConfig,
    LeidenCommunityConfig,
    build_igraph,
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
    parser.add_argument("--min-dist", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resolution", type=float, default=1.0)
    parser.add_argument("--evaluation-sample-size", type=int, default=2500)
    parser.add_argument("--evaluation-neighbors", type=int, default=15)
    parser.add_argument("--graph-min-weight", type=float, default=0.0)
    parser.add_argument("--web-neighbors", type=int, default=6)
    parser.add_argument(
        "--portfolio-output",
        help="Optional destination for the generated browser JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    embedding_dir = Path(args.embedding_dir)
    output_dir = Path(args.output_dir)

    print(f"Loading finalized embeddings from {embedding_dir}")
    song_index, raw_embeddings, embedding_manifest = load_embedding_artifacts(embedding_dir)
    print(
        f"Embedding matrix: {raw_embeddings.shape[0]:,} songs x "
        f"{raw_embeddings.shape[1]:,} dimensions"
    )

    projection_config = EmbeddingProjectionConfig(
        n_neighbors=args.neighbors,
        min_dist=args.min_dist,
        random_state=args.seed,
        evaluation_sample_size=args.evaluation_sample_size,
        evaluation_neighbors=args.evaluation_neighbors,
    )
    print("Fitting reproducible 3D UMAP and PCA baseline")
    umap_coordinates, umap_model, pca_coordinates, pca_model = fit_projection_models(
        raw_embeddings,
        projection_config,
    )
    print("Evaluating projection fidelity")
    diagnostics = projection_diagnostics(
        raw_embeddings,
        umap_coordinates,
        pca_coordinates,
        pca_model,
        projection_config,
    )

    print("Building weighted graph from UMAP's high-dimensional neighborhoods")
    song_edges = umap_graph_edge_frame(
        umap_model,
        song_index,
        min_weight=args.graph_min_weight,
    )
    print(f"Song graph edges: {len(song_edges):,}")

    knn_config = EmbeddingKNNGraphConfig(
        n_neighbors=args.neighbors,
        metric="cosine",
        symmetrize="union",
        min_similarity=args.graph_min_weight,
        normalize_vectors=True,
        n_jobs=1,
    )
    leiden_config = LeidenCommunityConfig(
        resolution=args.resolution,
        random_state=args.seed,
        n_iterations=-1,
        partition="rb_configuration",
    )
    song_graph = build_igraph(song_index, song_edges)
    print("Running weighted Leiden community detection")
    community_membership, graph_metrics = run_leiden_communities(
        song_graph,
        leiden_config,
    )
    graph_metrics["graph_source"] = "umap_fuzzy_simplicial_graph"
    print(
        f"Communities: {graph_metrics['n_communities']:,}; "
        f"modularity: {graph_metrics['modularity']:.4f}"
    )

    normalized_embeddings = prepare_embedding_matrix(raw_embeddings, knn_config)
    song_membership = membership_frame(song_index, community_membership)
    community_summary = community_summary_frame(
        song_membership,
        song_edges,
        normalized_embeddings,
        top_songs=8,
        top_artists=8,
    )
    community_edges = community_graph_edge_frame(song_membership, song_edges)
    community_paths = save_embedding_community_artifacts(
        output_dir,
        edges=song_edges,
        membership=song_membership,
        summary=community_summary,
        community_edges=community_edges,
        graph_metrics=graph_metrics,
        knn_config=knn_config,
        leiden_config=leiden_config,
        embedding_dir=embedding_dir,
        embedding_manifest=embedding_manifest,
        write_song_graphml=False,
    )

    atlas_projection = projection_frame(
        song_index,
        umap_coordinates,
        song_membership,
    )
    web_payload = build_web_atlas_payload(
        atlas_projection,
        community_summary,
        song_edges,
        diagnostics,
        neighbor_count=args.web_neighbors,
    )
    atlas_paths = save_embedding_atlas_artifacts(
        output_dir,
        projection=atlas_projection,
        diagnostics=diagnostics,
        web_payload=web_payload,
    )

    if args.portfolio_output:
        destination = Path(args.portfolio_output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(atlas_paths["web_atlas"], destination)
        atlas_paths["portfolio_web_atlas"] = destination

    print("\nProjection diagnostics:")
    print(
        f"  UMAP trustworthiness: "
        f"{diagnostics['umap']['trustworthiness']:.4f}"
    )
    print(
        f"  UMAP neighbor overlap: "
        f"{diagnostics['umap']['mean_neighbor_overlap']:.4f}"
    )
    print(
        f"  PCA 3D explained variance: "
        f"{diagnostics['pca']['cumulative_explained_variance_ratio']:.4f}"
    )
    print("\nArtifacts:")
    for name, path in {**community_paths, **atlas_paths}.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
