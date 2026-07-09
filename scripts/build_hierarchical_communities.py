#!/usr/bin/env python3
"""Build a stable Region-Community-Neighborhood CPM hierarchy."""

from __future__ import annotations

import argparse
from pathlib import Path

import pyarrow.parquet as pq

from src.community_interpretability import CommunityInterpretabilityConfig
from src.data import load_corpus
from src.embedding_communities import build_igraph, load_embedding_artifacts
from src.hierarchical_communities import (
    CPMHierarchyConfig,
    build_hierarchical_communities,
    save_hierarchical_community_artifacts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embedding-dir",
        default="data/processed/cohere_embeddings",
    )
    parser.add_argument(
        "--corpus",
        default="data/processed/corpus.parquet",
    )
    parser.add_argument(
        "--edges",
        default="outputs/embedding_communities/embedding_knn_edges.parquet",
    )
    parser.add_argument(
        "--baseline-membership",
        default="outputs/embedding_communities/leiden_song_communities.parquet",
    )
    parser.add_argument(
        "--nmf-model",
        default="outputs/topic_modeling/stanlyric_nmf_model.joblib",
    )
    parser.add_argument(
        "--nmf-topic-terms",
        default="outputs/topic_modeling/nmf_topic_terms.csv",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/hierarchical_communities",
    )
    parser.add_argument(
        "--skip-resolution-profile",
        action="store_true",
        help="Skip Leiden's adaptive profile and run only the shared multiseed grid.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = CPMHierarchyConfig()
    interpretability_config = CommunityInterpretabilityConfig(
        top_terms=12,
        representative_songs=8,
        boundary_songs=8,
        top_nmf_topics=5,
        silhouette_sample_size=3_000,
        silhouette_min_per_community=3,
        random_state=config.random_state,
    )

    print(f"Loading embeddings: {args.embedding_dir}")
    song_index, embeddings, manifest = load_embedding_artifacts(
        args.embedding_dir,
        mmap_mode="r",
    )
    corpus = load_corpus(args.corpus)
    edges = pq.read_table(args.edges).to_pandas()
    baseline_path = Path(args.baseline_membership)
    baseline = pq.read_table(baseline_path).to_pandas() if baseline_path.exists() else None
    graph = build_igraph(song_index, edges)
    print(
        f"Inputs: {len(song_index):,} songs, {embeddings.shape[1]:,} dimensions, "
        f"{len(edges):,} weighted edges"
    )
    if manifest:
        print(f"Embedding model: {manifest['embedding_config']['model']}")

    result = build_hierarchical_communities(
        graph=graph,
        edges=edges,
        song_index=song_index,
        corpus=corpus,
        embeddings=embeddings,
        nmf_model_path=args.nmf_model,
        nmf_topic_terms_path=args.nmf_topic_terms,
        baseline_membership=baseline,
        config=config,
        interpretability_config=interpretability_config,
        run_resolution_profile=not args.skip_resolution_profile,
        progress=True,
    )
    paths = save_hierarchical_community_artifacts(args.output_dir, result)

    print("\nSelected hierarchy:")
    for key in (
        "songs",
        "regions",
        "communities",
        "neighborhoods",
        "split_communities",
        "terminal_middle_communities",
        "middle_resolution",
        "middle_seed_ari",
        "region_resolution",
        "region_seed_ari",
    ):
        print(f"  {key}: {result.run_summary[key]}")

    print("\nMiddle resolution stability:")
    middle_columns = [
        "resolution",
        "n_communities",
        "median_seed_ari",
        "median_seed_nvi",
        "adjacent_resolution_ari",
        "largest_community_share",
        "small_song_share",
    ]
    print(
        result.middle_sweep.stability[middle_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.5f}",
        )
    )

    print("\nHierarchy sizes:")
    size_summary = (
        result.hierarchy_nodes.groupby("level")["size"]
        .agg(["count", "min", "median", "max"])
        .reindex(["region", "community", "neighborhood"])
    )
    print(size_summary.to_string())

    print("\nArtifacts:")
    for name, path in paths.items():
        size_mb = Path(path).stat().st_size / 1024 / 1024
        print(f"  {name}: {path} ({size_mb:.2f} MiB)")


if __name__ == "__main__":
    main()
