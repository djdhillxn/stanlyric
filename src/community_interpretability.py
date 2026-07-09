"""Interpretability analysis for embedding-derived song communities."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics import silhouette_samples
from sklearn.preprocessing import normalize

from src.text import normalize_text
from src.topic_analysis import normalize_topic_weights
from src.topic_modeling import LYRIC_STOP_WORDS


INTERPRETABILITY_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class CommunityInterpretabilityConfig:
    """Controls lexical, embedding, graph, artist, and NMF explanations."""

    min_df: int = 5
    max_df: float = 0.75
    max_features: int = 40_000
    ngram_range: tuple[int, int] = (1, 2)
    top_terms: int = 12
    min_term_song_count: int = 3
    min_community_prevalence: float = 0.015
    representative_songs: int = 8
    boundary_songs: int = 8
    top_nmf_topics: int = 5
    silhouette_sample_size: int = 3_000
    silhouette_min_per_community: int = 5
    random_state: int = 42


@dataclass
class CommunityInterpretabilityResult:
    """All analysis tables plus the compact browser representation."""

    community_metrics: pd.DataFrame
    community_terms: pd.DataFrame
    community_nmf_topics: pd.DataFrame
    representative_songs: pd.DataFrame
    boundary_songs: pd.DataFrame
    web_payload: dict[str, Any]
    run_summary: dict[str, Any]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def align_community_inputs(
    corpus: pd.DataFrame,
    membership: pd.DataFrame,
    embeddings: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Align community labels and embedding rows to corpus doc_id order."""
    required_corpus = {"doc_id", "title", "artist", "lyrics"}
    required_membership = {"doc_id", "community_id", "community_rank", "embedding_row"}
    missing_corpus = required_corpus - set(corpus.columns)
    missing_membership = required_membership - set(membership.columns)
    if missing_corpus:
        raise ValueError("Corpus is missing columns: " + ", ".join(sorted(missing_corpus)))
    if missing_membership:
        raise ValueError("Membership is missing columns: " + ", ".join(sorted(missing_membership)))
    if corpus["doc_id"].duplicated().any() or membership["doc_id"].duplicated().any():
        raise ValueError("Corpus and membership doc_ids must be unique.")
    if len(corpus) != len(membership) or len(corpus) != embeddings.shape[0]:
        raise ValueError("Corpus, membership, and embedding row counts must match.")

    membership = membership.copy()
    membership["doc_id"] = membership["doc_id"].astype(str)
    lookup = membership.set_index("doc_id")
    corpus_ids = corpus["doc_id"].astype(str)
    missing = corpus_ids[~corpus_ids.isin(lookup.index)]
    if len(missing):
        raise ValueError(f"Membership is missing {len(missing):,} corpus doc_ids.")

    aligned_membership = lookup.loc[corpus_ids].reset_index()
    embedding_rows = aligned_membership["embedding_row"].to_numpy(dtype=np.int32)
    if len(np.unique(embedding_rows)) != len(embedding_rows):
        raise ValueError("Embedding rows in membership must be unique.")
    aligned_embeddings = np.asarray(embeddings[embedding_rows], dtype=np.float32)
    community_labels = aligned_membership["community_id"].to_numpy(dtype=np.int32)
    aligned = corpus.reset_index(drop=True).copy()
    aligned["community_id"] = community_labels
    aligned["community_rank"] = aligned_membership["community_rank"].to_numpy(dtype=np.int32)
    return aligned, aligned_embeddings, embedding_rows


def build_binary_lyric_features(
    texts: pd.Series,
    config: CommunityInterpretabilityConfig | None = None,
) -> tuple[CountVectorizer, csr_matrix]:
    """Build binary song-term incidence so repeated choruses count only once."""
    config = config or CommunityInterpretabilityConfig()
    stop_words = set(ENGLISH_STOP_WORDS)
    stop_words.update(LYRIC_STOP_WORDS)
    vectorizer = CountVectorizer(
        preprocessor=normalize_text,
        lowercase=False,
        stop_words=sorted(stop_words),
        strip_accents="unicode",
        ngram_range=config.ngram_range,
        min_df=config.min_df,
        max_df=config.max_df,
        max_features=config.max_features,
        binary=True,
        dtype=np.int32,
        token_pattern=r"(?u)\b[a-z][a-z0-9']+\b",
    )
    matrix = vectorizer.fit_transform(texts.fillna("").astype(str)).tocsr()
    return vectorizer, matrix


def community_term_frame(
    binary_terms: csr_matrix,
    feature_names: np.ndarray,
    labels: np.ndarray,
    community_order: pd.DataFrame,
    config: CommunityInterpretabilityConfig | None = None,
) -> pd.DataFrame:
    """Calculate binary-incidence c-TF-IDF, prevalence, lift, and log-odds."""
    config = config or CommunityInterpretabilityConfig()
    labels = np.asarray(labels, dtype=np.int32)
    community_ids = community_order["community_id"].to_numpy(dtype=np.int32)
    community_to_position = {
        int(community_id): position for position, community_id in enumerate(community_ids)
    }
    positions = np.asarray(
        [community_to_position[int(community_id)] for community_id in labels],
        dtype=np.int32,
    )
    assignment = csr_matrix(
        (
            np.ones(len(labels), dtype=np.int32),
            (positions, np.arange(len(labels), dtype=np.int32)),
        ),
        shape=(len(community_ids), len(labels)),
    )
    class_counts = (assignment @ binary_terms).tocsr()
    global_counts = np.asarray(binary_terms.sum(axis=0)).ravel().astype(np.float64)
    class_totals = np.asarray(class_counts.sum(axis=1)).ravel().astype(np.float64)
    average_class_total = float(np.mean(class_totals))
    idf = np.log1p(
        np.divide(
            average_class_total,
            global_counts,
            out=np.zeros_like(global_counts),
            where=global_counts > 0,
        )
    )
    community_sizes = np.bincount(positions, minlength=len(community_ids)).astype(int)
    rank_by_id = community_order.set_index("community_id")["community_rank"].to_dict()

    rows: list[dict[str, Any]] = []
    n_songs = len(labels)
    for class_position, community_id in enumerate(community_ids):
        count_row = class_counts.getrow(class_position)
        term_indices = count_row.indices
        song_counts = count_row.data.astype(np.float64)
        if not len(term_indices):
            continue
        prevalence = song_counts / community_sizes[class_position]
        min_prevalence_count = max(
            config.min_term_song_count,
            math.ceil(community_sizes[class_position] * config.min_community_prevalence),
        )
        eligible = song_counts >= min_prevalence_count
        term_indices = term_indices[eligible]
        song_counts = song_counts[eligible]
        prevalence = prevalence[eligible]
        if not len(term_indices):
            continue

        ctfidf = (song_counts / max(class_totals[class_position], 1.0)) * idf[term_indices]
        corpus_prevalence = global_counts[term_indices] / n_songs
        lift = np.divide(
            prevalence,
            corpus_prevalence,
            out=np.zeros_like(prevalence),
            where=corpus_prevalence > 0,
        )
        log_odds_z = binary_log_odds_z(
            community_counts=song_counts,
            community_size=community_sizes[class_position],
            corpus_counts=global_counts[term_indices],
            corpus_size=n_songs,
        )
        repeated_token_phrase = np.asarray(
            [
                len(tokens := str(feature_names[index]).split()) > 1 and len(set(tokens)) == 1
                for index in term_indices
            ],
            dtype=bool,
        )
        distinctive = (lift > 1.0) & (log_odds_z > 0.0) & ~repeated_token_phrase
        term_indices = term_indices[distinctive]
        song_counts = song_counts[distinctive]
        prevalence = prevalence[distinctive]
        ctfidf = ctfidf[distinctive]
        corpus_prevalence = corpus_prevalence[distinctive]
        lift = lift[distinctive]
        log_odds_z = log_odds_z[distinctive]
        if not len(term_indices):
            continue

        # c-TF-IDF rewards community relevance; this multiplier suppresses terms
        # that are no more prevalent here than in the corpus as a whole.
        distinctiveness_score = ctfidf * np.log1p(lift - 1.0)
        candidate_order = np.argsort(-distinctiveness_score)
        ctfidf_order = np.argsort(-ctfidf)
        ctfidf_ranks = np.empty(len(ctfidf_order), dtype=np.int32)
        ctfidf_ranks[ctfidf_order] = np.arange(1, len(ctfidf_order) + 1)
        selected = select_diverse_term_positions(
            feature_names[term_indices[candidate_order]],
            max_terms=config.top_terms,
        )
        for rank, candidate_position in enumerate(selected, start=1):
            local_position = candidate_order[candidate_position]
            term_index = term_indices[local_position]
            term = str(feature_names[term_index])
            rows.append(
                {
                    "community_id": int(community_id),
                    "community_rank": int(rank_by_id[int(community_id)]),
                    "term_rank": rank,
                    "term": term,
                    "term_type": "bigram" if " " in term else "unigram",
                    "distinctiveness_score": float(distinctiveness_score[local_position]),
                    "ctfidf_score": float(ctfidf[local_position]),
                    "ctfidf_rank": int(ctfidf_ranks[local_position]),
                    "song_count": int(song_counts[local_position]),
                    "song_prevalence": float(prevalence[local_position]),
                    "corpus_prevalence": float(corpus_prevalence[local_position]),
                    "prevalence_lift": float(lift[local_position]),
                    "log_odds_z": float(log_odds_z[local_position]),
                }
            )
    return (
        pd.DataFrame(rows)
        .sort_values(
            ["community_rank", "term_rank"],
            kind="stable",
        )
        .reset_index(drop=True)
    )


def binary_log_odds_z(
    *,
    community_counts: np.ndarray,
    community_size: int,
    corpus_counts: np.ndarray,
    corpus_size: int,
) -> np.ndarray:
    """Return smoothed log-odds z-scores for song-level term presence."""
    inside_present = np.asarray(community_counts, dtype=np.float64) + 0.5
    inside_absent = community_size - community_counts + 0.5
    outside_present = corpus_counts - community_counts + 0.5
    outside_absent = corpus_size - community_size - (corpus_counts - community_counts) + 0.5
    log_odds = np.log(inside_present / inside_absent) - np.log(outside_present / outside_absent)
    standard_error = np.sqrt(
        1.0 / inside_present + 1.0 / inside_absent + 1.0 / outside_present + 1.0 / outside_absent
    )
    return np.divide(
        log_odds,
        standard_error,
        out=np.zeros_like(log_odds),
        where=standard_error > 0,
    )


def select_diverse_term_positions(
    terms: np.ndarray,
    *,
    max_terms: int,
) -> list[int]:
    """Select high-scoring terms while suppressing near-duplicate token sets."""
    selected: list[int] = []
    selected_tokens: list[set[str]] = []
    for position, term in enumerate(terms):
        tokens = set(str(term).split())
        duplicate = any(
            len(tokens & existing) / max(len(tokens | existing), 1) >= 0.8
            for existing in selected_tokens
        )
        if duplicate:
            continue
        selected.append(position)
        selected_tokens.append(tokens)
        if len(selected) >= max_terms:
            break
    return selected


def embedding_representatives_and_cohesion(
    aligned: pd.DataFrame,
    embeddings: np.ndarray,
    community_order: pd.DataFrame,
    config: CommunityInterpretabilityConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Find centroid-nearest songs and summarize within-community cosine cohesion."""
    config = config or CommunityInterpretabilityConfig()
    matrix = normalize(
        np.asarray(embeddings, dtype=np.float32),
        norm="l2",
        copy=True,
    ).astype(np.float32, copy=False)
    rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    rank_by_id = community_order.set_index("community_id")["community_rank"].to_dict()

    for community_id, group in aligned.groupby("community_id", sort=False):
        indices = group.index.to_numpy(dtype=np.int32)
        vectors = matrix[indices]
        centroid = vectors.mean(axis=0)
        centroid_norm = float(np.linalg.norm(centroid))
        if centroid_norm > 0:
            centroid /= centroid_norm
        similarities = vectors @ centroid
        top_count = min(config.representative_songs, len(indices))
        top_positions = np.argsort(-similarities)[:top_count]
        for rank, local_position in enumerate(top_positions, start=1):
            row = group.iloc[int(local_position)]
            rows.append(
                {
                    "community_id": int(community_id),
                    "community_rank": int(rank_by_id[int(community_id)]),
                    "representative_rank": rank,
                    "doc_id": str(row["doc_id"]),
                    "title": str(row["title"]),
                    "artist": str(row["artist"]),
                    "centroid_similarity": float(similarities[local_position]),
                }
            )
        metric_rows.append(
            {
                "community_id": int(community_id),
                "embedding_cohesion_mean": float(np.mean(similarities)),
                "embedding_cohesion_median": float(np.median(similarities)),
                "embedding_cohesion_p10": float(np.quantile(similarities, 0.10)),
            }
        )
    return (
        pd.DataFrame(rows).sort_values(
            ["community_rank", "representative_rank"],
            kind="stable",
        ),
        pd.DataFrame(metric_rows),
    )


def graph_metrics_and_boundaries(
    aligned: pd.DataFrame,
    edges: pd.DataFrame,
    embedding_rows: np.ndarray,
    community_order: pd.DataFrame,
    config: CommunityInterpretabilityConfig | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Calculate weighted conductance and rank cross-community boundary songs."""
    config = config or CommunityInterpretabilityConfig()
    n_nodes = len(aligned)
    corpus_row_by_embedding_row = np.empty(n_nodes, dtype=np.int32)
    corpus_row_by_embedding_row[embedding_rows] = np.arange(n_nodes, dtype=np.int32)
    source_embedding = edges["source_row"].to_numpy(dtype=np.int32)
    target_embedding = edges["target_row"].to_numpy(dtype=np.int32)
    source = corpus_row_by_embedding_row[source_embedding]
    target = corpus_row_by_embedding_row[target_embedding]
    weights = edges["weight"].to_numpy(dtype=np.float64)
    labels = aligned["community_id"].to_numpy(dtype=np.int32)
    community_ids = community_order["community_id"].to_numpy(dtype=np.int32)
    community_to_position = {
        int(community_id): position for position, community_id in enumerate(community_ids)
    }
    label_positions = np.asarray(
        [community_to_position[int(value)] for value in labels],
        dtype=np.int32,
    )
    source_positions = label_positions[source]
    target_positions = label_positions[target]
    internal_mask = source_positions == target_positions

    node_strength = np.bincount(
        np.concatenate([source, target]),
        weights=np.concatenate([weights, weights]),
        minlength=n_nodes,
    )
    external_mask = ~internal_mask
    external_source = source[external_mask]
    external_target = target[external_mask]
    external_weights = weights[external_mask]
    node_external_strength = np.bincount(
        np.concatenate([external_source, external_target]),
        weights=np.concatenate([external_weights, external_weights]),
        minlength=n_nodes,
    )
    node_external_edges = np.bincount(
        np.concatenate([external_source, external_target]),
        minlength=n_nodes,
    )

    n_communities = len(community_ids)
    volume = np.bincount(
        label_positions,
        weights=node_strength,
        minlength=n_communities,
    )
    internal_weight = np.bincount(
        source_positions[internal_mask],
        weights=weights[internal_mask],
        minlength=n_communities,
    )
    internal_edge_count = np.bincount(
        source_positions[internal_mask],
        minlength=n_communities,
    )
    cut_weight = np.bincount(
        np.concatenate(
            [
                source_positions[external_mask],
                target_positions[external_mask],
            ]
        ),
        weights=np.concatenate([external_weights, external_weights]),
        minlength=n_communities,
    )
    total_volume = float(volume.sum())
    denominator = np.minimum(volume, total_volume - volume)
    conductance = np.divide(
        cut_weight,
        denominator,
        out=np.zeros_like(cut_weight),
        where=denominator > 0,
    )
    internal_strength_fraction = np.divide(
        2.0 * internal_weight,
        volume,
        out=np.zeros_like(internal_weight),
        where=volume > 0,
    )
    mean_internal_weight = np.divide(
        internal_weight,
        internal_edge_count,
        out=np.zeros_like(internal_weight),
        where=internal_edge_count > 0,
    )
    graph_metrics = pd.DataFrame(
        {
            "community_id": community_ids,
            "graph_volume": volume,
            "internal_edge_count": internal_edge_count.astype(int),
            "internal_weight_sum": internal_weight,
            "mean_internal_weight": mean_internal_weight,
            "cut_weight": cut_weight,
            "conductance": conductance,
            "internal_strength_fraction": internal_strength_fraction,
        }
    )

    boundary_ratio = np.divide(
        node_external_strength,
        node_strength,
        out=np.zeros_like(node_strength),
        where=node_strength > 0,
    )
    boundary_score = node_external_strength * (1.0 + boundary_ratio)
    candidate_rows: list[int] = []
    for community_id in community_ids:
        community_rows = np.flatnonzero(labels == community_id)
        eligible = community_rows[node_external_strength[community_rows] > 0]
        order = eligible[np.argsort(-boundary_score[eligible])]
        candidate_rows.extend(order[: config.boundary_songs].tolist())

    neighbor_community_lookup = boundary_neighbor_communities(
        selected_rows=np.asarray(candidate_rows, dtype=np.int32),
        source=source,
        target=target,
        source_labels=labels[source],
        target_labels=labels[target],
        weights=weights,
    )
    rank_by_id = community_order.set_index("community_id")["community_rank"].to_dict()
    boundary_rows: list[dict[str, Any]] = []
    for community_id in community_ids:
        community_rows = [row for row in candidate_rows if int(labels[row]) == int(community_id)]
        for rank, row_index in enumerate(community_rows, start=1):
            song = aligned.iloc[row_index]
            neighbors = neighbor_community_lookup.get(row_index, [])
            boundary_rows.append(
                {
                    "community_id": int(community_id),
                    "community_rank": int(rank_by_id[int(community_id)]),
                    "boundary_rank": rank,
                    "doc_id": str(song["doc_id"]),
                    "title": str(song["title"]),
                    "artist": str(song["artist"]),
                    "total_strength": float(node_strength[row_index]),
                    "external_strength": float(node_external_strength[row_index]),
                    "external_strength_ratio": float(boundary_ratio[row_index]),
                    "external_edge_count": int(node_external_edges[row_index]),
                    "neighbor_community_count": len(neighbors),
                    "neighbor_communities": "; ".join(
                        f"{community} ({strength:.3f})" for community, strength in neighbors
                    ),
                }
            )
    return graph_metrics, pd.DataFrame(boundary_rows)


def boundary_neighbor_communities(
    *,
    selected_rows: np.ndarray,
    source: np.ndarray,
    target: np.ndarray,
    source_labels: np.ndarray,
    target_labels: np.ndarray,
    weights: np.ndarray,
) -> dict[int, list[tuple[int, float]]]:
    """Aggregate external edge strength by neighboring community for selected nodes."""
    selected = set(int(value) for value in selected_rows)
    strengths: dict[int, dict[int, float]] = {row: {} for row in selected}
    for left, right, left_label, right_label, weight in zip(
        source,
        target,
        source_labels,
        target_labels,
        weights,
    ):
        if left_label == right_label:
            continue
        if int(left) in selected:
            mapping = strengths[int(left)]
            mapping[int(right_label)] = mapping.get(int(right_label), 0.0) + float(weight)
        if int(right) in selected:
            mapping = strengths[int(right)]
            mapping[int(left_label)] = mapping.get(int(left_label), 0.0) + float(weight)
    return {
        row: sorted(mapping.items(), key=lambda item: (-item[1], item[0]))
        for row, mapping in strengths.items()
    }


def artist_diversity_metrics(
    aligned: pd.DataFrame,
    community_order: pd.DataFrame,
) -> pd.DataFrame:
    """Summarize artist concentration, entropy, and effective diversity."""
    rows: list[dict[str, Any]] = []
    for community_id in community_order["community_id"]:
        group = aligned[aligned["community_id"] == community_id]
        counts = group["artist"].fillna("").astype(str).value_counts()
        shares = counts.to_numpy(dtype=np.float64) / len(group)
        entropy_nats = -float(np.sum(shares * np.log(shares))) if len(shares) else 0.0
        normalized_entropy = entropy_nats / math.log(len(shares)) if len(shares) > 1 else 0.0
        rows.append(
            {
                "community_id": int(community_id),
                "artist_count": int(len(counts)),
                "dominant_artist": str(counts.index[0]) if len(counts) else "",
                "dominant_artist_song_count": int(counts.iloc[0]) if len(counts) else 0,
                "dominant_artist_share": float(shares[0]) if len(shares) else 0.0,
                "artist_entropy_bits": float(entropy_nats / math.log(2)),
                "artist_entropy_normalized": float(normalized_entropy),
                "effective_artist_count": float(math.exp(entropy_nats)),
            }
        )
    return pd.DataFrame(rows)


def sampled_silhouette_metrics(
    embeddings: np.ndarray,
    labels: np.ndarray,
    community_order: pd.DataFrame,
    config: CommunityInterpretabilityConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Estimate original-space cosine silhouette with a stratified sample."""
    config = config or CommunityInterpretabilityConfig()
    sample_indices = stratified_sample_indices(
        labels,
        sample_size=config.silhouette_sample_size,
        min_per_group=config.silhouette_min_per_community,
        random_state=config.random_state,
    )
    sample_labels = labels[sample_indices]
    values = silhouette_samples(
        np.asarray(embeddings[sample_indices], dtype=np.float32),
        sample_labels,
        metric="cosine",
    )
    sample_frame = pd.DataFrame(
        {
            "community_id": sample_labels.astype(int),
            "silhouette": values.astype(float),
        }
    )
    metrics = sample_frame.groupby("community_id", as_index=False).agg(
        silhouette_estimate=("silhouette", "mean"),
        silhouette_sample_count=("silhouette", "size"),
        silhouette_negative_share=("silhouette", lambda values: float((values < 0).mean())),
    )
    summary = {
        "silhouette_sample_size": int(len(sample_indices)),
        "silhouette_global_mean": float(np.mean(values)),
        "silhouette_global_median": float(np.median(values)),
        "silhouette_negative_share": float(np.mean(values < 0)),
    }
    all_communities = community_order[["community_id"]]
    return all_communities.merge(metrics, on="community_id", how="left"), summary


def stratified_sample_indices(
    labels: np.ndarray,
    *,
    sample_size: int,
    min_per_group: int,
    random_state: int,
) -> np.ndarray:
    """Sample proportionally while guaranteeing representation for every group."""
    labels = np.asarray(labels)
    groups, counts = np.unique(labels, return_counts=True)
    sample_size = min(int(sample_size), len(labels))
    allocations = np.minimum(counts, min_per_group).astype(int)
    remaining = sample_size - int(allocations.sum())
    if remaining < 0:
        raise ValueError("sample_size is too small for min_per_group.")

    capacity = counts - allocations
    if remaining:
        ideal = remaining * counts / counts.sum()
        extra = np.minimum(np.floor(ideal).astype(int), capacity)
        allocations += extra
        remaining -= int(extra.sum())
    while remaining > 0:
        capacity = counts - allocations
        available = np.flatnonzero(capacity > 0)
        if not len(available):
            break
        priorities = counts[available] / (allocations[available] + 1)
        selected = available[int(np.argmax(priorities))]
        allocations[selected] += 1
        remaining -= 1

    rng = np.random.default_rng(random_state)
    sampled = []
    for group, allocation in zip(groups, allocations):
        indices = np.flatnonzero(labels == group)
        sampled.extend(rng.choice(indices, size=allocation, replace=False).tolist())
    return np.asarray(sorted(sampled), dtype=np.int32)


def community_nmf_topic_frame(
    corpus: pd.DataFrame,
    labels: np.ndarray,
    community_order: pd.DataFrame,
    *,
    nmf_model_path: str | Path,
    nmf_topic_terms_path: str | Path,
) -> pd.DataFrame:
    """Average full normalized NMF topic profiles within every community."""
    artifact = joblib.load(nmf_model_path)
    vectorizer = artifact["vectorizer"]
    model = artifact["model"]
    tfidf = vectorizer.transform(corpus["lyrics"].fillna("").astype(str))
    raw_topics = model.transform(tfidf).astype(np.float32)
    topic_shares = normalize_topic_weights(raw_topics)
    covered = topic_shares.sum(axis=1) > 0
    corpus_mean = topic_shares[covered].mean(axis=0)
    corpus_mean = corpus_mean / max(float(corpus_mean.sum()), 1e-12)

    topic_terms = pd.read_csv(nmf_topic_terms_path)
    terms_by_topic = topic_terms.set_index("topic_id")["top_terms"].astype(str).to_dict()
    rows: list[dict[str, Any]] = []
    rank_by_id = community_order.set_index("community_id")["community_rank"].to_dict()
    for community_id in community_order["community_id"]:
        mask = labels == community_id
        community_mean = topic_shares[mask].mean(axis=0)
        community_mean = community_mean / max(float(community_mean.sum()), 1e-12)
        lift = np.divide(
            community_mean,
            corpus_mean,
            out=np.zeros_like(community_mean),
            where=corpus_mean > 0,
        )
        bridge_score = community_mean * np.log2(1.0 + lift)
        order = np.argsort(-bridge_score)
        for bridge_rank, topic_id in enumerate(order, start=1):
            rows.append(
                {
                    "community_id": int(community_id),
                    "community_rank": int(rank_by_id[int(community_id)]),
                    "bridge_rank": bridge_rank,
                    "topic_id": int(topic_id),
                    "community_mean_share": float(community_mean[topic_id]),
                    "corpus_mean_share": float(corpus_mean[topic_id]),
                    "lift_vs_corpus": float(lift[topic_id]),
                    "bridge_score": float(bridge_score[topic_id]),
                    "top_terms": terms_by_topic[int(topic_id)],
                }
            )
    return (
        pd.DataFrame(rows)
        .sort_values(
            ["community_rank", "bridge_rank"],
            kind="stable",
        )
        .reset_index(drop=True)
    )


def assemble_community_metrics(
    aligned: pd.DataFrame,
    community_order: pd.DataFrame,
    *,
    terms: pd.DataFrame,
    cohesion: pd.DataFrame,
    graph_metrics: pd.DataFrame,
    artist_metrics: pd.DataFrame,
    silhouette_metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Combine all community-level diagnostics into one table."""
    sizes = (
        aligned.groupby("community_id", as_index=False)
        .size()
        .rename(columns={"size": "community_size"})
    )
    labels = (
        terms[terms["term_rank"] <= 4]
        .groupby("community_id")["term"]
        .apply(lambda values: " / ".join(values))
        .rename("term_label")
        .reset_index()
    )
    metrics = community_order[["community_id", "community_rank"]].merge(
        sizes,
        on="community_id",
        how="left",
    )
    for frame in [labels, cohesion, graph_metrics, artist_metrics, silhouette_metrics]:
        metrics = metrics.merge(frame, on="community_id", how="left")
    return metrics.sort_values("community_rank", kind="stable").reset_index(drop=True)


def build_interpretability_web_payload(
    *,
    metrics: pd.DataFrame,
    terms: pd.DataFrame,
    nmf_topics: pd.DataFrame,
    representatives: pd.DataFrame,
    boundaries: pd.DataFrame,
    run_summary: dict[str, Any],
    config: CommunityInterpretabilityConfig,
) -> dict[str, Any]:
    """Build a compact, presentation-focused community insight payload."""
    communities: list[dict[str, Any]] = []
    for metric in metrics.sort_values("community_rank").itertuples(index=False):
        community_id = int(metric.community_id)
        term_rows = terms[terms["community_id"] == community_id].head(config.top_terms)
        nmf_rows = nmf_topics[nmf_topics["community_id"] == community_id].head(
            config.top_nmf_topics
        )
        representative_rows = representatives[representatives["community_id"] == community_id].head(
            config.representative_songs
        )
        boundary_rows = boundaries[boundaries["community_id"] == community_id].head(
            config.boundary_songs
        )
        communities.append(
            {
                "id": community_id,
                "rank": int(metric.community_rank),
                "size": int(metric.community_size),
                "label": str(metric.term_label),
                "metrics": {
                    "embedding_cohesion": float(metric.embedding_cohesion_mean),
                    "conductance": float(metric.conductance),
                    "internal_strength_fraction": float(metric.internal_strength_fraction),
                    "silhouette_estimate": float(metric.silhouette_estimate),
                    "artist_count": int(metric.artist_count),
                    "artist_entropy_normalized": float(metric.artist_entropy_normalized),
                    "dominant_artist": str(metric.dominant_artist),
                    "dominant_artist_share": float(metric.dominant_artist_share),
                },
                "terms": [
                    {
                        "term": str(row.term),
                        "type": str(row.term_type),
                        "distinctiveness": float(row.distinctiveness_score),
                        "ctfidf": float(row.ctfidf_score),
                        "prevalence": float(row.song_prevalence),
                        "lift": float(row.prevalence_lift),
                        "log_odds_z": float(row.log_odds_z),
                    }
                    for row in term_rows.itertuples(index=False)
                ],
                "nmf_topics": [
                    {
                        "topic_id": int(row.topic_id),
                        "mean_share": float(row.community_mean_share),
                        "lift": float(row.lift_vs_corpus),
                        "terms": str(row.top_terms),
                    }
                    for row in nmf_rows.itertuples(index=False)
                ],
                "representative_songs": [
                    {
                        "doc_id": str(row.doc_id),
                        "title": str(row.title),
                        "artist": str(row.artist),
                        "centroid_similarity": float(row.centroid_similarity),
                    }
                    for row in representative_rows.itertuples(index=False)
                ],
                "boundary_songs": [
                    {
                        "doc_id": str(row.doc_id),
                        "title": str(row.title),
                        "artist": str(row.artist),
                        "external_strength_ratio": float(row.external_strength_ratio),
                        "neighbor_community_count": int(row.neighbor_community_count),
                        "neighbor_communities": str(row.neighbor_communities),
                    }
                    for row in boundary_rows.itertuples(index=False)
                ],
            }
        )
    return {
        "schema_version": INTERPRETABILITY_SCHEMA_VERSION,
        "generated_at": utc_now_iso(),
        "method": {
            "term_weighting": "binary_song_incidence_c_tf_idf",
            "display_ranking": "c_tf_idf_times_log1p_prevalence_lift_above_one",
            "ngram_range": list(config.ngram_range),
            "chorus_control": "each term counts at most once per song",
            "nmf_bridge_topics": 40,
            "silhouette_space": "original_1024d_cosine_embeddings",
            "graph_metric": "weighted_umap_fuzzy_membership",
        },
        "summary": run_summary,
        "communities": communities,
    }


def analyze_embedding_communities(
    *,
    corpus: pd.DataFrame,
    membership: pd.DataFrame,
    edges: pd.DataFrame,
    embeddings: np.ndarray,
    nmf_model_path: str | Path,
    nmf_topic_terms_path: str | Path,
    config: CommunityInterpretabilityConfig | None = None,
) -> CommunityInterpretabilityResult:
    """Run the complete community interpretability workflow."""
    config = config or CommunityInterpretabilityConfig()
    aligned, aligned_embeddings, embedding_rows = align_community_inputs(
        corpus,
        membership,
        embeddings,
    )
    community_order = (
        membership[["community_id", "community_rank"]]
        .drop_duplicates()
        .sort_values("community_rank")
        .reset_index(drop=True)
    )
    labels = aligned["community_id"].to_numpy(dtype=np.int32)

    vectorizer, binary_terms = build_binary_lyric_features(
        aligned["lyrics"],
        config,
    )
    terms = community_term_frame(
        binary_terms,
        vectorizer.get_feature_names_out(),
        labels,
        community_order,
        config,
    )
    representatives, cohesion = embedding_representatives_and_cohesion(
        aligned,
        aligned_embeddings,
        community_order,
        config,
    )
    graph_metrics, boundaries = graph_metrics_and_boundaries(
        aligned,
        edges,
        embedding_rows,
        community_order,
        config,
    )
    artist_metrics = artist_diversity_metrics(aligned, community_order)
    silhouette_metrics, silhouette_summary = sampled_silhouette_metrics(
        aligned_embeddings,
        labels,
        community_order,
        config,
    )
    nmf_topics = community_nmf_topic_frame(
        aligned,
        labels,
        community_order,
        nmf_model_path=nmf_model_path,
        nmf_topic_terms_path=nmf_topic_terms_path,
    )
    metrics = assemble_community_metrics(
        aligned,
        community_order,
        terms=terms,
        cohesion=cohesion,
        graph_metrics=graph_metrics,
        artist_metrics=artist_metrics,
        silhouette_metrics=silhouette_metrics,
    )
    run_summary = {
        "created_at": utc_now_iso(),
        "songs": int(len(aligned)),
        "communities": int(len(community_order)),
        "vocabulary_size": int(binary_terms.shape[1]),
        "graph_edges": int(len(edges)),
        "median_community_size": float(metrics["community_size"].median()),
        "median_embedding_cohesion": float(metrics["embedding_cohesion_mean"].median()),
        "median_conductance": float(metrics["conductance"].median()),
        "median_artist_entropy_normalized": float(metrics["artist_entropy_normalized"].median()),
        **silhouette_summary,
        "config": asdict(config),
    }
    web_payload = build_interpretability_web_payload(
        metrics=metrics,
        terms=terms,
        nmf_topics=nmf_topics,
        representatives=representatives,
        boundaries=boundaries,
        run_summary=run_summary,
        config=config,
    )
    return CommunityInterpretabilityResult(
        community_metrics=metrics,
        community_terms=terms,
        community_nmf_topics=nmf_topics,
        representative_songs=representatives,
        boundary_songs=boundaries,
        web_payload=web_payload,
        run_summary=run_summary,
    )


def save_community_interpretability_artifacts(
    output_dir: str | Path,
    result: CommunityInterpretabilityResult,
) -> dict[str, Path]:
    """Save complete analysis tables and the compact portfolio JSON."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "metrics": output_dir / "community_metrics.parquet",
        "metrics_csv": output_dir / "community_metrics.csv",
        "terms": output_dir / "community_terms.parquet",
        "nmf_topics": output_dir / "community_nmf_topics.parquet",
        "representatives": output_dir / "community_representative_songs.parquet",
        "boundaries": output_dir / "community_boundary_songs.parquet",
        "summary": output_dir / "community_interpretability_summary.json",
        "web_insights": output_dir / "stanlyric_community_insights.json",
    }
    _write_parquet(result.community_metrics, paths["metrics"])
    result.community_metrics.to_csv(paths["metrics_csv"], index=False)
    _write_parquet(result.community_terms, paths["terms"])
    _write_parquet(result.community_nmf_topics, paths["nmf_topics"])
    _write_parquet(result.representative_songs, paths["representatives"])
    _write_parquet(result.boundary_songs, paths["boundaries"])
    with paths["summary"].open("w", encoding="utf-8") as f:
        json.dump(result.run_summary, f, indent=2, sort_keys=True)
        f.write("\n")
    with paths["web_insights"].open("w", encoding="utf-8") as f:
        json.dump(result.web_payload, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    return paths


def _write_parquet(df: pd.DataFrame, path: str | Path) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("Writing interpretability artifacts requires pyarrow.") from exc

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, path)
