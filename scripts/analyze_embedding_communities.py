#!/usr/bin/env python3
"""Explain Leiden song communities with lyrics, embeddings, graph metrics, and NMF."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from src.community_interpretability import (
    CommunityInterpretabilityConfig,
    analyze_embedding_communities,
    save_community_interpretability_artifacts,
)
from src.data import load_corpus


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/processed/corpus.parquet")
    parser.add_argument(
        "--embedding-matrix",
        default="data/processed/cohere_embeddings/song_embeddings_float32.npy",
    )
    parser.add_argument(
        "--membership",
        default="outputs/embedding_communities/leiden_song_communities.parquet",
    )
    parser.add_argument(
        "--edges",
        default="outputs/embedding_communities/embedding_knn_edges.parquet",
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
        default="outputs/embedding_communities/interpretability",
    )
    parser.add_argument("--max-features", type=int, default=40_000)
    parser.add_argument("--top-terms", type=int, default=12)
    parser.add_argument("--silhouette-sample-size", type=int, default=3_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = CommunityInterpretabilityConfig(
        max_features=args.max_features,
        top_terms=args.top_terms,
        silhouette_sample_size=args.silhouette_sample_size,
        random_state=args.seed,
    )
    print(f"Loading corpus: {args.corpus}")
    corpus = load_corpus(args.corpus)
    membership = pq.read_table(args.membership).to_pandas()
    edges = pq.read_table(args.edges).to_pandas()
    embeddings = np.load(args.embedding_matrix, mmap_mode="r")
    print(
        f"Inputs: {len(corpus):,} songs, {embeddings.shape[1]:,} dimensions, "
        f"{len(edges):,} graph edges"
    )

    result = analyze_embedding_communities(
        corpus=corpus,
        membership=membership,
        edges=edges,
        embeddings=embeddings,
        nmf_model_path=args.nmf_model,
        nmf_topic_terms_path=args.nmf_topic_terms,
        config=config,
    )
    paths = save_community_interpretability_artifacts(args.output_dir, result)

    print("\nSummary:")
    for key, value in result.run_summary.items():
        if key != "config":
            print(f"  {key}: {value}")
    print("\nLargest communities:")
    print(
        result.community_metrics[
            [
                "community_rank",
                "community_size",
                "term_label",
                "embedding_cohesion_mean",
                "conductance",
                "silhouette_estimate",
            ]
        ]
        .head(12)
        .to_string(index=False)
    )
    print("\nArtifacts:")
    for name, path in paths.items():
        size_mb = Path(path).stat().st_size / 1024 / 1024
        print(f"  {name}: {path} ({size_mb:.2f} MiB)")


if __name__ == "__main__":
    main()
