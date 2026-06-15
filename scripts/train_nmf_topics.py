#!/usr/bin/env python3
"""Fit and evaluate StanLyric's shared TF-IDF and NMF topic model."""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data import load_corpus
from src.topic_modeling import (
    NMFSearchConfig,
    TfidfFeatureConfig,
    build_tfidf_features,
    document_topic_frame,
    evaluate_nmf_models,
    fit_nmf,
    representative_songs_frame,
    save_topic_model_artifacts,
    select_topic_count,
    topic_terms_frame,
)


def _integer_tuple(value: str) -> tuple[int, ...]:
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/processed/corpus.parquet")
    parser.add_argument("--output-dir", default="outputs/topic_modeling")
    parser.add_argument("--topic-counts", type=_integer_tuple, default=(20, 30, 40, 50, 60))
    parser.add_argument("--seeds", type=_integer_tuple, default=(42, 123))
    parser.add_argument("--min-df", type=int, default=10)
    parser.add_argument("--max-df", type=float, default=0.45)
    parser.add_argument("--max-features", type=int, default=30_000)
    parser.add_argument("--max-iter", type=int, default=250)
    parser.add_argument("--top-terms", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    corpus = load_corpus(args.corpus)
    feature_config = TfidfFeatureConfig(
        min_df=args.min_df,
        max_df=args.max_df,
        max_features=args.max_features,
    )
    search_config = NMFSearchConfig(
        topic_counts=args.topic_counts,
        random_seeds=args.seeds,
        top_n_terms=args.top_terms,
        max_iter=args.max_iter,
    )

    print(f"Building TF-IDF features for {len(corpus):,} songs")
    vectorizer, matrix = build_tfidf_features(corpus["lyrics"], feature_config)
    print(
        f"TF-IDF shape: {matrix.shape[0]:,} songs x "
        f"{matrix.shape[1]:,} terms; nonzero entries: {matrix.nnz:,}"
    )

    search_result = evaluate_nmf_models(
        matrix,
        vectorizer.get_feature_names_out(),
        search_config,
    )
    selected_topics = select_topic_count(search_result.summary)
    selected_runs = search_result.run_metrics[
        search_result.run_metrics["n_topics"] == selected_topics
    ].sort_values(
        ["coherence_npmi", "topic_diversity", "normalized_reconstruction_error"],
        ascending=[False, False, True],
    )
    selected_seed = int(selected_runs.iloc[0]["seed"])
    print("\nModel-selection summary:")
    print(search_result.summary.to_string(index=False))
    print(f"\nSelected {selected_topics} topics with final seed {selected_seed}")

    model, document_topic_matrix, converged = fit_nmf(
        matrix,
        n_topics=selected_topics,
        random_state=selected_seed,
        config=search_config,
    )
    final_topic_terms = topic_terms_frame(
        model.components_,
        vectorizer.get_feature_names_out(),
        top_n=search_config.top_n_terms,
        n_topics=selected_topics,
        seed=selected_seed,
    )
    document_topics = document_topic_frame(corpus, document_topic_matrix, top_n=3)
    representative_songs = representative_songs_frame(
        corpus,
        document_topic_matrix,
        top_n=5,
    )
    paths = save_topic_model_artifacts(
        output_dir=Path(args.output_dir),
        vectorizer=vectorizer,
        model=model,
        feature_config=feature_config,
        search_config=search_config,
        search_result=search_result,
        final_topic_terms=final_topic_terms,
        document_topics=document_topics,
        representative_songs=representative_songs,
    )
    print(f"Final model converged: {converged}; iterations: {model.n_iter_}")
    print("\nFinal topics:")
    print(final_topic_terms[["topic_id", "top_terms"]].to_string(index=False))
    print("\nArtifacts:")
    for name, path in paths.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
