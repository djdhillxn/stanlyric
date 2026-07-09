"""Stable three-level CPM hierarchy over the StanLyric song graph."""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from itertools import combinations, product
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.sparse import coo_matrix
from sklearn.metrics import adjusted_rand_score
from sklearn.metrics.cluster import contingency_matrix
from sklearn.preprocessing import normalize
from tqdm.auto import tqdm

from src.community_interpretability import (
    CommunityInterpretabilityConfig,
    artist_diversity_metrics,
    assemble_community_metrics,
    build_binary_lyric_features,
    community_term_frame,
    embedding_representatives_and_cohesion,
    graph_metrics_and_boundaries,
    sampled_silhouette_metrics,
)
from src.topic_analysis import normalize_topic_weights


HIERARCHY_SCHEMA_VERSION = 1
LEVELS = ("region", "community", "neighborhood")


@dataclass(frozen=True)
class CPMHierarchyConfig:
    """Controls CPM discovery, stability selection, and adaptive refinement."""

    middle_resolutions: tuple[float, ...] = (
        0.00022,
        0.00026,
        0.00030,
        0.00035,
        0.00041,
        0.00048,
        0.00056,
        0.00065,
    )
    middle_seeds: tuple[int, ...] = (11, 29, 42, 71, 101)
    middle_iterations: int = 4
    middle_min_communities: int = 45
    middle_max_communities: int = 190
    middle_max_largest_song_share: float = 0.16
    middle_max_small_song_share: float = 0.03
    middle_score_tolerance: float = 0.02
    region_resolution_multipliers: tuple[float, ...] = (
        0.19,
        0.20,
        0.21,
        0.22,
        0.23,
        0.24,
        0.25,
        0.26,
        0.28,
        0.32,
    )
    region_seeds: tuple[int, ...] = (11, 29, 42, 71, 101)
    region_iterations: int = 4
    region_min_count: int = 6
    region_max_count: int = 24
    region_max_largest_song_share: float = 0.45
    neighborhood_resolution_multipliers: tuple[float, ...] = (
        1.35,
        1.65,
        2.00,
        2.40,
    )
    neighborhood_seeds: tuple[int, ...] = (11, 42, 71)
    neighborhood_iterations: int = 2
    neighborhood_min_parent_size: int = 200
    neighborhood_min_child_size: int = 30
    neighborhood_max_small_song_share: float = 0.05
    neighborhood_min_seed_ari: float = 0.80
    neighborhood_min_internal_retention: float = 0.55
    neighborhood_min_cohesion_gain: float = 0.003
    neighborhood_min_topic_js: float = 0.001
    small_community_size: int = 30
    profile_resolution_range: tuple[float, float] = (0.00020, 0.00070)
    profile_seed: int = 42
    profile_iterations: int = 2
    profile_min_count_change: int = 8
    profile_min_log_resolution_change: float = 0.12
    random_state: int = 42


@dataclass
class ResolutionSweepResult:
    """All runs and seed-agreement diagnostics for one resolution sweep."""

    runs: pd.DataFrame
    stability: pd.DataFrame
    memberships: dict[tuple[float, int], np.ndarray]


@dataclass
class HierarchyInterpretabilityResult:
    """Interpretability tables shared by all hierarchy levels."""

    node_metrics: pd.DataFrame
    terms: pd.DataFrame
    nmf_topics: pd.DataFrame
    representative_songs: pd.DataFrame
    boundary_songs: pd.DataFrame
    silhouette_summary: dict[str, Any]


@dataclass
class HierarchicalCommunityResult:
    """Complete structural and interpretability artifacts for the hierarchy."""

    song_membership: pd.DataFrame
    hierarchy_nodes: pd.DataFrame
    hierarchy_edges: pd.DataFrame
    middle_profile: pd.DataFrame
    middle_sweep: ResolutionSweepResult
    region_sweep: ResolutionSweepResult
    neighborhood_diagnostics: pd.DataFrame
    interpretability: HierarchyInterpretabilityResult
    web_payload: dict[str, Any]
    run_summary: dict[str, Any]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def variation_of_information(
    labels_left: np.ndarray,
    labels_right: np.ndarray,
    *,
    normalized: bool = True,
) -> float:
    """Return variation of information between two hard partitions."""
    labels_left = np.asarray(labels_left)
    labels_right = np.asarray(labels_right)
    if labels_left.shape != labels_right.shape:
        raise ValueError("Partition labels must have identical shapes.")
    if labels_left.ndim != 1 or not len(labels_left):
        raise ValueError("Partition labels must be non-empty one-dimensional arrays.")

    table = contingency_matrix(labels_left, labels_right, sparse=True).astype(float)
    n_samples = float(table.sum())
    row_prob = np.asarray(table.sum(axis=1)).ravel() / n_samples
    col_prob = np.asarray(table.sum(axis=0)).ravel() / n_samples
    joint = table.tocoo()
    joint_prob = joint.data / n_samples
    mutual_information = float(
        np.sum(joint_prob * np.log(joint_prob / (row_prob[joint.row] * col_prob[joint.col])))
    )
    entropy_left = -float(np.sum(row_prob[row_prob > 0] * np.log(row_prob[row_prob > 0])))
    entropy_right = -float(np.sum(col_prob[col_prob > 0] * np.log(col_prob[col_prob > 0])))
    value = max(entropy_left + entropy_right - 2.0 * mutual_information, 0.0)
    if normalized:
        value /= math.log(len(labels_left)) if len(labels_left) > 1 else 1.0
    return float(value)


def adjusted_rand(labels_left: np.ndarray, labels_right: np.ndarray) -> float:
    """Calculate ARI without sklearn's high-class-count classification warning."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The number of unique classes is greater than 50%",
            category=UserWarning,
        )
        return float(adjusted_rand_score(labels_left, labels_right))


def aligned_assignment_stability(
    reference_labels: np.ndarray,
    alternative_memberships: Iterable[np.ndarray],
    *,
    sample_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Measure per-node agreement after overlap-aligning alternative labels."""
    reference_labels = np.asarray(reference_labels, dtype=np.int32)
    weights = (
        np.ones(len(reference_labels), dtype=np.float64)
        if sample_weights is None
        else np.asarray(sample_weights, dtype=np.float64)
    )
    if len(weights) != len(reference_labels):
        raise ValueError("Assignment-stability weights must match labels.")

    agreement = np.zeros(len(reference_labels), dtype=np.float64)
    run_count = 0
    for alternative in alternative_memberships:
        alternative = np.asarray(alternative, dtype=np.int32)
        if alternative.shape != reference_labels.shape:
            raise ValueError("All assignment-stability partitions must align.")
        table = coo_matrix(
            (weights, (reference_labels, alternative)),
            shape=(
                int(reference_labels.max()) + 1,
                int(alternative.max()) + 1,
            ),
        ).tocsc()
        mapping = np.zeros(table.shape[1], dtype=np.int32)
        for column in range(table.shape[1]):
            start, stop = table.indptr[column : column + 2]
            rows = table.indices[start:stop]
            values = table.data[start:stop]
            if not len(rows):
                continue
            mapping[column] = int(rows[int(np.argmax(values))])
        agreement += mapping[alternative] == reference_labels
        run_count += 1
    if run_count == 0:
        return np.ones(len(reference_labels), dtype=np.float64)
    return (agreement / run_count).astype(np.float32)


def discover_cpm_resolution_profile(
    graph: Any,
    config: CPMHierarchyConfig | None = None,
) -> pd.DataFrame:
    """Use Leiden's bisection profile to discover meaningful CPM change points."""
    config = config or CPMHierarchyConfig()
    try:
        import leidenalg as la
    except ImportError as exc:
        raise ImportError("CPM profiling requires leidenalg.") from exc

    optimiser = la.Optimiser()
    optimiser.set_rng_seed(config.profile_seed)
    profile = optimiser.resolution_profile(
        graph,
        la.CPMVertexPartition,
        resolution_range=config.profile_resolution_range,
        weights="weight",
        bisect_func=lambda partition: len(partition),
        min_diff_bisect_value=config.profile_min_count_change,
        min_diff_resolution=config.profile_min_log_resolution_change,
        number_iterations=config.profile_iterations,
    )
    rows = []
    for partition in profile:
        sizes = np.asarray(partition.sizes(), dtype=np.int32)
        rows.append(
            {
                "resolution": float(partition.resolution_parameter),
                "n_communities": int(len(sizes)),
                "largest_community_size": int(sizes.max()),
                "median_community_size": float(np.median(sizes)),
                "smallest_community_size": int(sizes.min()),
                "quality": float(partition.quality()),
                "seed": config.profile_seed,
            }
        )
    return pd.DataFrame(rows).sort_values("resolution").reset_index(drop=True)


def run_cpm_resolution_sweep(
    graph: Any,
    *,
    resolutions: Iterable[float],
    seeds: Iterable[int],
    n_iterations: int,
    small_community_size: int = 30,
    node_sizes: np.ndarray | None = None,
    progress: bool = True,
    description: str = "CPM resolution sweep",
) -> ResolutionSweepResult:
    """Run CPM over a shared resolution grid and summarize seed stability."""
    try:
        import leidenalg as la
    except ImportError as exc:
        raise ImportError("CPM sweeps require leidenalg.") from exc

    resolutions = tuple(sorted({float(value) for value in resolutions}))
    seeds = tuple(int(value) for value in seeds)
    jobs = list(product(resolutions, seeds))
    iterator = tqdm(jobs, desc=description, unit="run", disable=not progress)
    rows: list[dict[str, Any]] = []
    memberships: dict[tuple[float, int], np.ndarray] = {}
    graph_size = graph.vcount()

    for resolution, seed in iterator:
        kwargs: dict[str, Any] = {
            "weights": "weight",
            "resolution_parameter": resolution,
        }
        if node_sizes is not None:
            kwargs["node_sizes"] = np.asarray(node_sizes, dtype=int).tolist()
        partition = la.find_partition(
            graph,
            la.CPMVertexPartition,
            n_iterations=n_iterations,
            seed=seed,
            **kwargs,
        )
        membership = np.asarray(partition.membership, dtype=np.int32)
        memberships[(resolution, seed)] = membership
        sizes = np.bincount(membership)
        small_mask = sizes < small_community_size
        small_song_count = int(sizes[small_mask].sum())
        rows.append(
            {
                "resolution": resolution,
                "seed": seed,
                "n_communities": int(len(sizes)),
                "quality": float(partition.quality()),
                "modularity": float(graph.modularity(membership.tolist(), weights="weight")),
                "largest_community_size": int(sizes.max()),
                "largest_community_share": float(sizes.max() / graph_size),
                "median_community_size": float(np.median(sizes)),
                "smallest_community_size": int(sizes.min()),
                "small_community_count": int(small_mask.sum()),
                "small_song_count": small_song_count,
                "small_song_share": float(small_song_count / graph_size),
            }
        )

    runs = pd.DataFrame(rows).sort_values(["resolution", "seed"]).reset_index(drop=True)
    stability = summarize_resolution_stability(runs, memberships)
    return ResolutionSweepResult(
        runs=runs,
        stability=stability,
        memberships=memberships,
    )


def summarize_resolution_stability(
    runs: pd.DataFrame,
    memberships: dict[tuple[float, int], np.ndarray],
) -> pd.DataFrame:
    """Measure within-resolution seed agreement and adjacent-resolution persistence."""
    rows: list[dict[str, Any]] = []
    medoid_labels: dict[float, np.ndarray] = {}
    for resolution, group in runs.groupby("resolution", sort=True):
        seeds = group["seed"].astype(int).tolist()
        pair_rows = []
        seed_ari: dict[int, list[float]] = {seed: [] for seed in seeds}
        seed_vi: dict[int, list[float]] = {seed: [] for seed in seeds}
        for seed_left, seed_right in combinations(seeds, 2):
            left = memberships[(float(resolution), seed_left)]
            right = memberships[(float(resolution), seed_right)]
            ari = adjusted_rand(left, right)
            nvi = variation_of_information(left, right, normalized=True)
            pair_rows.append((ari, nvi))
            seed_ari[seed_left].append(ari)
            seed_ari[seed_right].append(ari)
            seed_vi[seed_left].append(nvi)
            seed_vi[seed_right].append(nvi)

        if pair_rows:
            aris = np.asarray([row[0] for row in pair_rows], dtype=float)
            nvis = np.asarray([row[1] for row in pair_rows], dtype=float)
            medoid_seed = max(
                seeds,
                key=lambda seed: (
                    float(np.mean(seed_ari[seed])),
                    -float(np.mean(seed_vi[seed])),
                    -seed,
                ),
            )
        else:
            aris = np.asarray([1.0])
            nvis = np.asarray([0.0])
            medoid_seed = seeds[0]

        medoid_run = group[group["seed"] == medoid_seed].iloc[0]
        medoid_labels[float(resolution)] = memberships[(float(resolution), int(medoid_seed))]
        rows.append(
            {
                "resolution": float(resolution),
                "medoid_seed": int(medoid_seed),
                "median_seed_ari": float(np.median(aris)),
                "mean_seed_ari": float(np.mean(aris)),
                "min_seed_ari": float(np.min(aris)),
                "median_seed_nvi": float(np.median(nvis)),
                "mean_seed_nvi": float(np.mean(nvis)),
                "max_seed_nvi": float(np.max(nvis)),
                "n_communities": int(medoid_run["n_communities"]),
                "quality": float(medoid_run["quality"]),
                "modularity": float(medoid_run["modularity"]),
                "largest_community_size": int(medoid_run["largest_community_size"]),
                "largest_community_share": float(medoid_run["largest_community_share"]),
                "median_community_size": float(medoid_run["median_community_size"]),
                "smallest_community_size": int(medoid_run["smallest_community_size"]),
                "small_community_count": int(medoid_run["small_community_count"]),
                "small_song_share": float(medoid_run["small_song_share"]),
            }
        )

    summary = pd.DataFrame(rows).sort_values("resolution").reset_index(drop=True)
    previous_ari = np.full(len(summary), np.nan)
    previous_nvi = np.full(len(summary), np.nan)
    next_ari = np.full(len(summary), np.nan)
    next_nvi = np.full(len(summary), np.nan)
    resolutions = summary["resolution"].to_numpy(dtype=float)
    for index in range(1, len(resolutions)):
        previous = medoid_labels[float(resolutions[index - 1])]
        current = medoid_labels[float(resolutions[index])]
        ari = adjusted_rand(previous, current)
        nvi = variation_of_information(previous, current, normalized=True)
        previous_ari[index] = ari
        previous_nvi[index] = nvi
        next_ari[index - 1] = ari
        next_nvi[index - 1] = nvi
    summary["previous_resolution_ari"] = previous_ari
    summary["previous_resolution_nvi"] = previous_nvi
    summary["next_resolution_ari"] = next_ari
    summary["next_resolution_nvi"] = next_nvi
    summary["adjacent_resolution_ari"] = (
        summary[["previous_resolution_ari", "next_resolution_ari"]]
        .mean(axis=1, skipna=True)
        .fillna(1.0)
    )
    summary["adjacent_resolution_nvi"] = (
        summary[["previous_resolution_nvi", "next_resolution_nvi"]]
        .mean(axis=1, skipna=True)
        .fillna(0.0)
    )
    return summary


def selected_membership(
    sweep: ResolutionSweepResult,
    selected_row: pd.Series,
) -> np.ndarray:
    """Return a copy of the medoid membership for a selected stability row."""
    key = (float(selected_row["resolution"]), int(selected_row["medoid_seed"]))
    return np.asarray(sweep.memberships[key], dtype=np.int32).copy()


def score_middle_partition_candidates(
    stability: pd.DataFrame,
    config: CPMHierarchyConfig | None = None,
) -> pd.DataFrame:
    """Annotate middle-layer candidates with gates and the selection objective."""
    config = config or CPMHierarchyConfig()
    candidates = stability.copy()
    candidates["eligible"] = (
        candidates["n_communities"].between(
            config.middle_min_communities,
            config.middle_max_communities,
        )
        & (candidates["largest_community_share"] <= config.middle_max_largest_song_share)
        & (candidates["small_song_share"] <= config.middle_max_small_song_share)
    )
    candidates["selection_score"] = (
        0.55 * candidates["median_seed_ari"]
        + 0.25 * candidates["adjacent_resolution_ari"]
        + 0.15 * (1.0 - candidates["largest_community_share"])
        + 0.05 * (1.0 - candidates["small_song_share"])
    )
    candidates["near_optimal"] = False
    eligible = candidates[candidates["eligible"]]
    if eligible.empty:
        raise ValueError("No middle resolution passed the count, balance, and fragmentation gates.")
    best_score = float(eligible["selection_score"].max())
    candidates.loc[
        candidates["eligible"]
        & (candidates["selection_score"] >= best_score - config.middle_score_tolerance),
        "near_optimal",
    ] = True
    candidates["selected"] = False
    return candidates


def select_middle_partition(
    stability: pd.DataFrame,
    config: CPMHierarchyConfig | None = None,
) -> pd.Series:
    """Select a stable, balanced middle partition without targeting an exact count."""
    candidates = score_middle_partition_candidates(stability, config)
    parsimonious = candidates[candidates["near_optimal"]]
    return parsimonious.sort_values(
        ["resolution", "selection_score", "median_seed_ari"],
        ascending=[True, False, False],
        kind="stable",
    ).iloc[0]


def relabel_by_size(labels: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    """Relabel a partition deterministically from largest to smallest."""
    labels = np.asarray(labels, dtype=np.int32)
    old_labels, sizes = np.unique(labels, return_counts=True)
    order = np.lexsort((old_labels, -sizes))
    mapping = {int(old_labels[position]): rank for rank, position in enumerate(order)}
    relabeled = np.asarray([mapping[int(value)] for value in labels], dtype=np.int32)
    rows = [
        {
            "old_id": int(old_label),
            "new_id": int(mapping[int(old_label)]),
            "rank": int(mapping[int(old_label)] + 1),
            "size": int(size),
        }
        for old_label, size in zip(old_labels, sizes)
    ]
    return relabeled, pd.DataFrame(rows).sort_values("rank").reset_index(drop=True)


def aggregate_partition_graph(
    edges: pd.DataFrame,
    song_labels: np.ndarray,
) -> tuple[Any, np.ndarray, pd.DataFrame]:
    """Aggregate a song graph into a weighted graph over a fixed partition."""
    try:
        import igraph as ig
    except ImportError as exc:
        raise ImportError("Hierarchy aggregation requires igraph.") from exc

    song_labels = np.asarray(song_labels, dtype=np.int32)
    community_count = int(song_labels.max()) + 1
    node_sizes = np.bincount(song_labels, minlength=community_count).astype(np.int32)
    source = edges["source_row"].to_numpy(dtype=np.int32)
    target = edges["target_row"].to_numpy(dtype=np.int32)
    weights = edges["weight"].to_numpy(dtype=np.float64)
    source_group = song_labels[source]
    target_group = song_labels[target]
    external = source_group != target_group
    left = np.minimum(source_group[external], target_group[external])
    right = np.maximum(source_group[external], target_group[external])
    aggregate_edges = (
        pd.DataFrame(
            {
                "source_row": left,
                "target_row": right,
                "weight": weights[external],
            }
        )
        .groupby(["source_row", "target_row"], as_index=False)
        .agg(weight=("weight", "sum"), song_edge_count=("weight", "size"))
        .sort_values(["source_row", "target_row"])
        .reset_index(drop=True)
    )
    graph = ig.Graph(
        n=community_count,
        edges=list(
            zip(
                aggregate_edges["source_row"].astype(int),
                aggregate_edges["target_row"].astype(int),
            )
        ),
        directed=False,
    )
    graph.es["weight"] = aggregate_edges["weight"].astype(float).tolist()
    graph.vs["node_size"] = node_sizes.astype(int).tolist()
    return graph, node_sizes, aggregate_edges


def score_region_partition_candidates(
    stability: pd.DataFrame,
    *,
    config: CPMHierarchyConfig | None = None,
) -> pd.DataFrame:
    """Annotate coarse-layer candidates with balance gates and stability scores."""
    config = config or CPMHierarchyConfig()
    candidates = stability.copy()
    candidates["eligible"] = candidates["n_communities"].between(
        config.region_min_count,
        config.region_max_count,
    ) & (candidates["largest_region_song_share"] <= config.region_max_largest_song_share)
    candidates["selection_score"] = (
        0.60 * candidates["median_seed_ari"]
        + 0.25 * candidates["adjacent_resolution_ari"]
        + 0.15 * (1.0 - candidates["largest_region_song_share"])
    )
    candidates["selected"] = False
    eligible = candidates[candidates["eligible"]]
    if eligible.empty:
        raise ValueError("No region resolution passed the requested count range.")
    return candidates


def select_region_partition(
    stability: pd.DataFrame,
    *,
    aggregate_node_sizes: np.ndarray | None = None,
    config: CPMHierarchyConfig | None = None,
) -> pd.Series:
    """Select a stable coarse partition from the middle-community graph."""
    candidates = score_region_partition_candidates(stability, config=config)
    eligible = candidates[candidates["eligible"]]
    return eligible.sort_values(
        ["selection_score", "median_seed_ari", "resolution"],
        ascending=[False, False, True],
        kind="stable",
    ).iloc[0]


def add_region_song_size_metrics(
    sweep: ResolutionSweepResult,
    aggregate_node_sizes: np.ndarray,
) -> pd.DataFrame:
    """Add actual song-count balance to a sweep over aggregated communities."""
    rows = []
    total_songs = float(np.sum(aggregate_node_sizes))
    for row in sweep.stability.itertuples(index=False):
        series = pd.Series(row._asdict())
        labels = selected_membership(sweep, series)
        sizes = np.bincount(
            labels,
            weights=np.asarray(aggregate_node_sizes, dtype=float),
        )
        values = row._asdict()
        values.update(
            {
                "largest_region_song_size": int(sizes.max()),
                "largest_region_song_share": float(sizes.max() / total_songs),
                "median_region_song_size": float(np.median(sizes)),
                "smallest_region_song_size": int(sizes.min()),
            }
        )
        rows.append(values)
    return pd.DataFrame(rows).sort_values("resolution").reset_index(drop=True)


def _cosine_cohesion(
    normalized_embeddings: np.ndarray,
    labels: np.ndarray,
) -> float:
    labels = np.asarray(labels, dtype=np.int32)
    weighted_sum = 0.0
    for label in np.unique(labels):
        vectors = normalized_embeddings[labels == label]
        centroid = vectors.mean(axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm:
            centroid /= norm
        weighted_sum += float(np.sum(vectors @ centroid))
    return weighted_sum / len(labels)


def _topic_js_separation(
    topic_shares: np.ndarray,
    labels: np.ndarray,
) -> float:
    labels = np.asarray(labels, dtype=np.int32)
    parent = topic_shares.mean(axis=0).astype(np.float64)
    parent /= max(float(parent.sum()), 1e-12)
    weighted = 0.0
    for label in np.unique(labels):
        mask = labels == label
        child = topic_shares[mask].mean(axis=0).astype(np.float64)
        child /= max(float(child.sum()), 1e-12)
        divergence = float(jensenshannon(parent, child, base=2.0) ** 2)
        weighted += int(mask.sum()) * divergence
    return weighted / len(labels)


def _internal_weight_retention(graph: Any, labels: np.ndarray) -> float:
    if graph.ecount() == 0:
        return 1.0
    edge_array = np.asarray(graph.get_edgelist(), dtype=np.int32)
    weights = np.asarray(graph.es["weight"], dtype=np.float64)
    retained = labels[edge_array[:, 0]] == labels[edge_array[:, 1]]
    return float(weights[retained].sum() / max(float(weights.sum()), 1e-12))


def _neighborhood_candidate_metrics(
    graph: Any,
    labels: np.ndarray,
    *,
    normalized_embeddings: np.ndarray,
    topic_shares: np.ndarray,
    parent_cohesion: float,
    min_child_size: int,
) -> dict[str, Any]:
    sizes = np.bincount(labels)
    small = sizes < min_child_size
    embedding_cohesion = _cosine_cohesion(normalized_embeddings, labels)
    return {
        "n_children": int(len(sizes)),
        "largest_child_size": int(sizes.max()),
        "median_child_size": float(np.median(sizes)),
        "small_child_count": int(small.sum()),
        "small_song_share": float(sizes[small].sum() / len(labels)),
        "internal_weight_retention": _internal_weight_retention(graph, labels),
        "embedding_cohesion": embedding_cohesion,
        "embedding_cohesion_gain": embedding_cohesion - parent_cohesion,
        "topic_js_separation": _topic_js_separation(topic_shares, labels),
    }


def build_adaptive_neighborhoods(
    graph: Any,
    middle_labels: np.ndarray,
    *,
    normalized_embeddings: np.ndarray,
    topic_shares: np.ndarray,
    middle_resolution: float,
    config: CPMHierarchyConfig | None = None,
    progress: bool = True,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Split suitable middle communities into stable, constrained neighborhoods."""
    config = config or CPMHierarchyConfig()
    middle_labels = np.asarray(middle_labels, dtype=np.int32)
    neighborhood_labels = np.full(len(middle_labels), -1, dtype=np.int32)
    neighborhood_stability = np.ones(len(middle_labels), dtype=np.float32)
    diagnostic_rows: list[dict[str, Any]] = []
    selected_rows: list[dict[str, Any]] = []
    next_neighborhood_id = 0
    middle_ids = np.unique(middle_labels)
    iterator = tqdm(
        middle_ids,
        desc="Adaptive neighborhood splits",
        unit="community",
        disable=not progress,
    )

    for middle_id in iterator:
        global_rows = np.flatnonzero(middle_labels == middle_id)
        parent_size = len(global_rows)
        parent_cohesion = _cosine_cohesion(
            normalized_embeddings[global_rows],
            np.zeros(parent_size, dtype=np.int32),
        )
        if parent_size < config.neighborhood_min_parent_size:
            neighborhood_labels[global_rows] = next_neighborhood_id
            selected_rows.append(
                {
                    "community_id": int(middle_id),
                    "parent_size": parent_size,
                    "split_status": "below_min_parent_size",
                    "selected_resolution": float("nan"),
                    "selected_seed": -1,
                    "n_children": 1,
                    "selected_seed_ari": 1.0,
                    "selected_seed_nvi": 0.0,
                    "mean_assignment_stability": 1.0,
                }
            )
            next_neighborhood_id += 1
            continue

        subgraph = graph.induced_subgraph(global_rows.tolist())
        resolutions = tuple(
            middle_resolution * multiplier
            for multiplier in config.neighborhood_resolution_multipliers
        )
        sweep = run_cpm_resolution_sweep(
            subgraph,
            resolutions=resolutions,
            seeds=config.neighborhood_seeds,
            n_iterations=config.neighborhood_iterations,
            small_community_size=config.neighborhood_min_child_size,
            progress=False,
            description=f"Community {middle_id + 1}",
        )
        candidate_rows = []
        for stability_row in sweep.stability.itertuples(index=False):
            row = pd.Series(stability_row._asdict())
            labels = selected_membership(sweep, row)
            metrics = _neighborhood_candidate_metrics(
                subgraph,
                labels,
                normalized_embeddings=normalized_embeddings[global_rows],
                topic_shares=topic_shares[global_rows],
                parent_cohesion=parent_cohesion,
                min_child_size=config.neighborhood_min_child_size,
            )
            accepted = (
                metrics["n_children"] >= 2
                and row["median_seed_ari"] >= config.neighborhood_min_seed_ari
                and metrics["small_child_count"] == 0
                and metrics["internal_weight_retention"]
                >= config.neighborhood_min_internal_retention
                and metrics["embedding_cohesion_gain"] >= config.neighborhood_min_cohesion_gain
                and metrics["topic_js_separation"] >= config.neighborhood_min_topic_js
            )
            score = (
                0.45 * float(row["median_seed_ari"])
                + 0.15 * metrics["internal_weight_retention"]
                + 0.20
                * min(
                    metrics["embedding_cohesion_gain"]
                    / max(config.neighborhood_min_cohesion_gain * 4.0, 1e-12),
                    1.0,
                )
                + 0.20
                * min(
                    metrics["topic_js_separation"]
                    / max(config.neighborhood_min_topic_js * 8.0, 1e-12),
                    1.0,
                )
                - metrics["small_song_share"]
            )
            candidate = {
                "community_id": int(middle_id),
                "parent_size": parent_size,
                "resolution": float(row["resolution"]),
                "medoid_seed": int(row["medoid_seed"]),
                "median_seed_ari": float(row["median_seed_ari"]),
                "median_seed_nvi": float(row["median_seed_nvi"]),
                **metrics,
                "accepted": bool(accepted),
                "selection_score": float(score),
            }
            candidate_rows.append(candidate)
            diagnostic_rows.append(candidate)

        candidates = pd.DataFrame(candidate_rows)
        accepted = candidates[candidates["accepted"]]
        if accepted.empty:
            chosen_labels = np.zeros(parent_size, dtype=np.int32)
            chosen_resolution = float("nan")
            chosen_seed = -1
            split_status = "no_candidate_passed_gates"
            chosen_seed_ari = 1.0
            chosen_seed_nvi = 0.0
            local_stability = np.ones(parent_size, dtype=np.float32)
        else:
            chosen = accepted.sort_values(
                [
                    "selection_score",
                    "median_seed_ari",
                    "internal_weight_retention",
                    "resolution",
                ],
                ascending=[False, False, False, True],
                kind="stable",
            ).iloc[0]
            key = (float(chosen["resolution"]), int(chosen["medoid_seed"]))
            chosen_labels = sweep.memberships[key]
            chosen_resolution = float(chosen["resolution"])
            chosen_seed = int(chosen["medoid_seed"])
            chosen_seed_ari = float(chosen["median_seed_ari"])
            chosen_seed_nvi = float(chosen["median_seed_nvi"])
            split_status = "split"
            local_stability = aligned_assignment_stability(
                chosen_labels,
                [
                    sweep.memberships[(chosen_resolution, seed)]
                    for seed in config.neighborhood_seeds
                ],
            )
            for row in diagnostic_rows:
                if (
                    row["community_id"] == int(middle_id)
                    and math.isclose(row["resolution"], chosen_resolution)
                    and row["medoid_seed"] == chosen_seed
                ):
                    row["selected"] = True

        neighborhood_stability[global_rows] = local_stability
        chosen_labels, child_order = relabel_by_size(chosen_labels)
        for child in child_order.itertuples(index=False):
            mask = chosen_labels == child.new_id
            neighborhood_labels[global_rows[mask]] = next_neighborhood_id
            next_neighborhood_id += 1
        selected_rows.append(
            {
                "community_id": int(middle_id),
                "parent_size": parent_size,
                "split_status": split_status,
                "selected_resolution": chosen_resolution,
                "selected_seed": chosen_seed,
                "n_children": int(len(child_order)),
                "selected_seed_ari": chosen_seed_ari,
                "selected_seed_nvi": chosen_seed_nvi,
                "mean_assignment_stability": float(np.mean(local_stability)),
            }
        )

    if np.any(neighborhood_labels < 0):
        raise RuntimeError("At least one song did not receive a neighborhood.")
    diagnostics = pd.DataFrame(diagnostic_rows)
    if not diagnostics.empty and "selected" not in diagnostics:
        diagnostics["selected"] = False
    elif not diagnostics.empty:
        diagnostics["selected"] = (
            diagnostics["selected"].astype("boolean").fillna(False).astype(bool)
        )
    return (
        neighborhood_labels,
        neighborhood_stability,
        diagnostics,
        pd.DataFrame(selected_rows),
    )


def load_nmf_topic_shares(
    corpus: pd.DataFrame,
    *,
    nmf_model_path: str | Path,
    nmf_topic_terms_path: str | Path,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Transform lyrics into normalized shares from the saved NMF model."""
    artifact = joblib.load(nmf_model_path)
    vectorizer = artifact["vectorizer"]
    model = artifact["model"]
    tfidf = vectorizer.transform(corpus["lyrics"].fillna("").astype(str))
    raw_topics = model.transform(tfidf).astype(np.float32)
    topic_shares = normalize_topic_weights(raw_topics).astype(np.float32)
    topic_terms = pd.read_csv(nmf_topic_terms_path)
    return topic_shares, topic_terms


def nmf_topic_frame_from_shares(
    topic_shares: np.ndarray,
    labels: np.ndarray,
    community_order: pd.DataFrame,
    topic_terms: pd.DataFrame,
) -> pd.DataFrame:
    """Average precomputed NMF shares within each hierarchy node."""
    covered = topic_shares.sum(axis=1) > 0
    corpus_mean = topic_shares[covered].mean(axis=0)
    corpus_mean = corpus_mean / max(float(corpus_mean.sum()), 1e-12)
    terms_by_topic = topic_terms.set_index("topic_id")["top_terms"].astype(str).to_dict()
    rank_by_id = community_order.set_index("community_id")["community_rank"].to_dict()
    rows = []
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
        for bridge_rank, topic_id in enumerate(
            np.argsort(-bridge_score),
            start=1,
        ):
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
    return pd.DataFrame(rows).sort_values(
        ["community_rank", "bridge_rank"],
        kind="stable",
    )


def build_song_hierarchy_membership(
    song_index: pd.DataFrame,
    *,
    region_labels: np.ndarray,
    middle_labels: np.ndarray,
    neighborhood_labels: np.ndarray,
    region_stability: np.ndarray | None = None,
    community_stability: np.ndarray | None = None,
    neighborhood_stability: np.ndarray | None = None,
) -> pd.DataFrame:
    """Create one strict Region-Community-Neighborhood path per song."""
    membership = song_index.copy().reset_index(drop=True)
    required = {"doc_id", "title", "artist"}
    missing = required - set(membership.columns)
    if missing:
        raise ValueError("Song index is missing: " + ", ".join(sorted(missing)))
    if not (
        len(membership) == len(region_labels) == len(middle_labels) == len(neighborhood_labels)
    ):
        raise ValueError("Hierarchy labels and song index must have equal lengths.")

    membership["embedding_row"] = np.arange(len(membership), dtype=np.int32)
    membership["region_id"] = np.asarray(region_labels, dtype=np.int32)
    membership["region_rank"] = membership["region_id"] + 1
    membership["community_id"] = np.asarray(middle_labels, dtype=np.int32)
    membership["community_rank"] = membership["community_id"] + 1
    membership["neighborhood_id"] = np.asarray(
        neighborhood_labels,
        dtype=np.int32,
    )
    for column, values in (
        ("region_assignment_stability", region_stability),
        ("community_assignment_stability", community_stability),
        ("neighborhood_assignment_stability", neighborhood_stability),
    ):
        membership[column] = (
            np.ones(len(membership), dtype=np.float32)
            if values is None
            else np.asarray(values, dtype=np.float32)
        )

    neighborhood_sizes = membership.groupby("neighborhood_id").size().sort_values(ascending=False)
    global_rank = {
        int(neighborhood_id): rank
        for rank, neighborhood_id in enumerate(neighborhood_sizes.index, start=1)
    }
    membership["neighborhood_rank"] = membership["neighborhood_id"].map(global_rank)
    local_order = (
        membership.groupby(["community_id", "neighborhood_id"], as_index=False)
        .size()
        .sort_values(
            ["community_id", "size", "neighborhood_id"],
            ascending=[True, False, True],
            kind="stable",
        )
    )
    local_order["neighborhood_rank_within_community"] = (
        local_order.groupby("community_id").cumcount() + 1
    )
    local_lookup = local_order.set_index("neighborhood_id")["neighborhood_rank_within_community"]
    membership["neighborhood_rank_within_community"] = (
        membership["neighborhood_id"].map(local_lookup).astype(np.int32)
    )
    assert_strict_hierarchy(membership)
    return membership


def assert_strict_hierarchy(membership: pd.DataFrame) -> None:
    """Raise when a child node maps to more than one parent."""
    community_parent_counts = membership.groupby("community_id")["region_id"].nunique()
    neighborhood_parent_counts = membership.groupby("neighborhood_id")["community_id"].nunique()
    if not community_parent_counts.eq(1).all():
        raise ValueError("At least one community belongs to multiple regions.")
    if not neighborhood_parent_counts.eq(1).all():
        raise ValueError("At least one neighborhood belongs to multiple communities.")


def hierarchy_structure_frames(
    membership: pd.DataFrame,
    *,
    middle_selection: pd.Series,
    region_selection: pd.Series,
    neighborhood_selections: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build hierarchy node and parent-child edge tables."""
    rows: list[dict[str, Any]] = []
    region_sizes = membership.groupby("region_id").size()
    for region_id, size in region_sizes.items():
        group = membership[membership["region_id"] == region_id]
        rows.append(
            {
                "node_id": f"R{int(region_id) + 1:03d}",
                "level": "region",
                "level_id": int(region_id),
                "level_rank": int(region_id) + 1,
                "parent_node_id": None,
                "size": int(size),
                "resolution": float(region_selection["resolution"]),
                "stability_ari": float(region_selection["median_seed_ari"]),
                "stability_nvi": float(region_selection["median_seed_nvi"]),
                "assignment_stability": float(group["region_assignment_stability"].mean()),
                "is_terminal": False,
            }
        )

    community_parent = membership.groupby("community_id")["region_id"].first()
    community_sizes = membership.groupby("community_id").size()
    selection_lookup = neighborhood_selections.set_index("community_id")
    for community_id, size in community_sizes.items():
        split = selection_lookup.loc[int(community_id)]
        group = membership[membership["community_id"] == community_id]
        rows.append(
            {
                "node_id": f"C{int(community_id) + 1:03d}",
                "level": "community",
                "level_id": int(community_id),
                "level_rank": int(community_id) + 1,
                "parent_node_id": (f"R{int(community_parent.loc[community_id]) + 1:03d}"),
                "size": int(size),
                "resolution": float(middle_selection["resolution"]),
                "stability_ari": float(middle_selection["median_seed_ari"]),
                "stability_nvi": float(middle_selection["median_seed_nvi"]),
                "assignment_stability": float(group["community_assignment_stability"].mean()),
                "is_terminal": bool(split["n_children"] == 1),
            }
        )

    neighborhood_group = membership.groupby("neighborhood_id", sort=True)
    for neighborhood_id, group in neighborhood_group:
        community_id = int(group["community_id"].iloc[0])
        selected = selection_lookup.loc[community_id]
        rows.append(
            {
                "node_id": f"N{int(neighborhood_id) + 1:04d}",
                "level": "neighborhood",
                "level_id": int(neighborhood_id),
                "level_rank": int(group["neighborhood_rank"].iloc[0]),
                "parent_node_id": f"C{community_id + 1:03d}",
                "size": int(len(group)),
                "resolution": float(selected["selected_resolution"]),
                "stability_ari": float(selected["selected_seed_ari"]),
                "stability_nvi": float(selected["selected_seed_nvi"]),
                "assignment_stability": float(group["neighborhood_assignment_stability"].mean()),
                "is_terminal": True,
            }
        )

    nodes = pd.DataFrame(rows)
    edges = (
        nodes[nodes["parent_node_id"].notna()][["parent_node_id", "node_id", "level"]]
        .rename(columns={"node_id": "child_node_id", "level": "child_level"})
        .reset_index(drop=True)
    )
    return nodes, edges


def analyze_hierarchy_interpretability(
    *,
    corpus: pd.DataFrame,
    membership: pd.DataFrame,
    edges: pd.DataFrame,
    embeddings: np.ndarray,
    topic_shares: np.ndarray,
    topic_terms: pd.DataFrame,
    hierarchy_nodes: pd.DataFrame,
    config: CommunityInterpretabilityConfig | None = None,
) -> HierarchyInterpretabilityResult:
    """Explain every hierarchy node with shared lexical and semantic evidence."""
    config = config or CommunityInterpretabilityConfig(
        top_terms=12,
        representative_songs=8,
        boundary_songs=8,
        top_nmf_topics=5,
        silhouette_sample_size=3_000,
        silhouette_min_per_community=3,
        random_state=42,
    )
    corpus_lookup = corpus.copy()
    corpus_lookup["doc_id"] = corpus_lookup["doc_id"].astype(str)
    corpus_lookup = corpus_lookup.set_index("doc_id")
    doc_ids = membership["doc_id"].astype(str)
    missing = doc_ids[~doc_ids.isin(corpus_lookup.index)]
    if len(missing):
        raise ValueError(f"Corpus is missing {len(missing):,} hierarchy songs.")
    aligned = corpus_lookup.loc[doc_ids].reset_index()
    aligned["title"] = membership["title"].astype(str).to_numpy()
    aligned["artist"] = membership["artist"].astype(str).to_numpy()
    vectorizer, binary_terms = build_binary_lyric_features(
        aligned["lyrics"],
        config,
    )
    feature_names = vectorizer.get_feature_names_out()
    embedding_rows = membership["embedding_row"].to_numpy(dtype=np.int32)
    aligned_embeddings = np.asarray(embeddings[embedding_rows], dtype=np.float32)

    metric_frames = []
    term_frames = []
    nmf_frames = []
    representative_frames = []
    boundary_frames = []
    silhouette_summary: dict[str, Any] = {}

    for level in LEVELS:
        id_column = f"{level}_id"
        rank_column = f"{level}_rank"
        labels = membership[id_column].to_numpy(dtype=np.int32)
        order = (
            membership[[id_column, rank_column]]
            .drop_duplicates()
            .rename(
                columns={
                    id_column: "community_id",
                    rank_column: "community_rank",
                }
            )
            .sort_values("community_rank")
            .reset_index(drop=True)
        )
        level_aligned = aligned.copy()
        level_aligned["community_id"] = labels
        level_aligned["community_rank"] = membership[rank_column].to_numpy(dtype=np.int32)
        terms = community_term_frame(
            binary_terms,
            feature_names,
            labels,
            order,
            config,
        )
        representatives, cohesion = embedding_representatives_and_cohesion(
            level_aligned,
            aligned_embeddings,
            order,
            config,
        )
        graph_metrics, boundaries = graph_metrics_and_boundaries(
            level_aligned,
            edges,
            embedding_rows,
            order,
            config,
        )
        artists = artist_diversity_metrics(level_aligned, order)
        silhouettes, level_silhouette_summary = sampled_silhouette_metrics(
            aligned_embeddings,
            labels,
            order,
            config,
        )
        nmf_topics = nmf_topic_frame_from_shares(
            topic_shares,
            labels,
            order,
            topic_terms,
        )
        metrics = assemble_community_metrics(
            level_aligned,
            order,
            terms=terms,
            cohesion=cohesion,
            graph_metrics=graph_metrics,
            artist_metrics=artists,
            silhouette_metrics=silhouettes,
        )
        for frame in (
            metrics,
            terms,
            nmf_topics,
            representatives,
            boundaries,
        ):
            frame.insert(0, "level", level)
            frame.rename(columns={"community_id": "level_id"}, inplace=True)
        metric_frames.append(metrics)
        term_frames.append(terms)
        nmf_frames.append(nmf_topics)
        representative_frames.append(representatives)
        boundary_frames.append(boundaries)
        silhouette_summary[level] = level_silhouette_summary

    node_metrics = pd.concat(metric_frames, ignore_index=True)
    node_metrics["node_id"] = node_metrics.apply(
        lambda row: hierarchy_node_id(row["level"], int(row["level_id"])),
        axis=1,
    )
    structural_columns = [
        "node_id",
        "parent_node_id",
        "resolution",
        "stability_ari",
        "stability_nvi",
        "assignment_stability",
        "is_terminal",
    ]
    node_metrics = node_metrics.merge(
        hierarchy_nodes[structural_columns],
        on="node_id",
        how="left",
        validate="one_to_one",
    )
    return HierarchyInterpretabilityResult(
        node_metrics=node_metrics,
        terms=pd.concat(term_frames, ignore_index=True),
        nmf_topics=pd.concat(nmf_frames, ignore_index=True),
        representative_songs=pd.concat(
            representative_frames,
            ignore_index=True,
        ),
        boundary_songs=pd.concat(boundary_frames, ignore_index=True),
        silhouette_summary=silhouette_summary,
    )


def hierarchy_node_id(level: str, level_id: int) -> str:
    if level == "region":
        return f"R{level_id + 1:03d}"
    if level == "community":
        return f"C{level_id + 1:03d}"
    if level == "neighborhood":
        return f"N{level_id + 1:04d}"
    raise ValueError(f"Unsupported hierarchy level: {level}")


def build_hierarchy_web_payload(
    *,
    membership: pd.DataFrame,
    nodes: pd.DataFrame,
    interpretability: HierarchyInterpretabilityResult,
    run_summary: dict[str, Any],
) -> dict[str, Any]:
    """Build a compact no-lyrics payload for later portfolio integration."""
    node_payload = []
    for node in nodes.itertuples(index=False):
        level = str(node.level)
        level_id = int(node.level_id)
        metric = interpretability.node_metrics[
            (interpretability.node_metrics["level"] == level)
            & (interpretability.node_metrics["level_id"] == level_id)
        ].iloc[0]
        terms = interpretability.terms[
            (interpretability.terms["level"] == level)
            & (interpretability.terms["level_id"] == level_id)
        ].head(10)
        topics = interpretability.nmf_topics[
            (interpretability.nmf_topics["level"] == level)
            & (interpretability.nmf_topics["level_id"] == level_id)
        ].head(4)
        representatives = interpretability.representative_songs[
            (interpretability.representative_songs["level"] == level)
            & (interpretability.representative_songs["level_id"] == level_id)
        ].head(5)
        boundaries = interpretability.boundary_songs[
            (interpretability.boundary_songs["level"] == level)
            & (interpretability.boundary_songs["level_id"] == level_id)
        ].head(5)
        node_payload.append(
            {
                "id": str(node.node_id),
                "level": level,
                "level_id": level_id,
                "rank": int(node.level_rank),
                "parent": (None if pd.isna(node.parent_node_id) else str(node.parent_node_id)),
                "size": int(node.size),
                "label": str(metric["term_label"]),
                "terminal": bool(node.is_terminal),
                "resolution": (None if pd.isna(node.resolution) else float(node.resolution)),
                "metrics": {
                    "embedding_cohesion": float(metric["embedding_cohesion_mean"]),
                    "conductance": float(metric["conductance"]),
                    "internal_strength_fraction": float(metric["internal_strength_fraction"]),
                    "silhouette_estimate": float(metric["silhouette_estimate"]),
                    "artist_count": int(metric["artist_count"]),
                    "artist_entropy_normalized": float(metric["artist_entropy_normalized"]),
                    "dominant_artist": str(metric["dominant_artist"]),
                    "dominant_artist_share": float(metric["dominant_artist_share"]),
                    "assignment_stability": float(node.assignment_stability),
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
                    for row in terms.itertuples(index=False)
                ],
                "nmf_topics": [
                    {
                        "topic_id": int(row.topic_id),
                        "share": float(row.community_mean_share),
                        "lift": float(row.lift_vs_corpus),
                        "terms": str(row.top_terms),
                    }
                    for row in topics.itertuples(index=False)
                ],
                "representative_songs": [
                    {
                        "doc_id": str(row.doc_id),
                        "title": str(row.title),
                        "artist": str(row.artist),
                        "centroid_similarity": float(row.centroid_similarity),
                    }
                    for row in representatives.itertuples(index=False)
                ],
                "boundary_songs": [
                    {
                        "doc_id": str(row.doc_id),
                        "title": str(row.title),
                        "artist": str(row.artist),
                        "external_strength_ratio": float(row.external_strength_ratio),
                        "neighbor_node_count": int(row.neighbor_community_count),
                    }
                    for row in boundaries.itertuples(index=False)
                ],
            }
        )

    return {
        "schema_version": HIERARCHY_SCHEMA_VERSION,
        "generated_at": utc_now_iso(),
        "method": {
            "algorithm": "Leiden",
            "objective": "Constant Potts Model",
            "construction": "stable middle, aggregated regions, constrained adaptive neighborhoods",
            "levels": list(LEVELS),
            "strict_nesting": True,
        },
        "summary": run_summary,
        "songs": {
            "doc_ids": membership["doc_id"].astype(str).tolist(),
            "region_ids": membership["region_id"].astype(int).tolist(),
            "community_ids": membership["community_id"].astype(int).tolist(),
            "neighborhood_ids": membership["neighborhood_id"].astype(int).tolist(),
            "region_stability": (membership["region_assignment_stability"].round(4).tolist()),
            "community_stability": (membership["community_assignment_stability"].round(4).tolist()),
            "neighborhood_stability": (
                membership["neighborhood_assignment_stability"].round(4).tolist()
            ),
        },
        "nodes": node_payload,
    }


def build_hierarchical_communities(
    *,
    graph: Any,
    edges: pd.DataFrame,
    song_index: pd.DataFrame,
    corpus: pd.DataFrame,
    embeddings: np.ndarray,
    nmf_model_path: str | Path,
    nmf_topic_terms_path: str | Path,
    baseline_membership: pd.DataFrame | None = None,
    config: CPMHierarchyConfig | None = None,
    interpretability_config: CommunityInterpretabilityConfig | None = None,
    run_resolution_profile: bool = True,
    progress: bool = True,
) -> HierarchicalCommunityResult:
    """Build and explain the complete strict three-level CPM hierarchy."""
    config = config or CPMHierarchyConfig()
    if len(song_index) != graph.vcount() or len(song_index) != embeddings.shape[0]:
        raise ValueError("Song index, graph, and embeddings must have equal rows.")

    corpus_lookup = corpus.copy()
    corpus_lookup["doc_id"] = corpus_lookup["doc_id"].astype(str)
    corpus_lookup = corpus_lookup.set_index("doc_id")
    song_ids = song_index["doc_id"].astype(str)
    aligned_corpus = corpus_lookup.loc[song_ids].reset_index()
    topic_shares, topic_terms = load_nmf_topic_shares(
        aligned_corpus,
        nmf_model_path=nmf_model_path,
        nmf_topic_terms_path=nmf_topic_terms_path,
    )
    normalized_embeddings = normalize(
        np.asarray(embeddings, dtype=np.float32),
        norm="l2",
        copy=True,
    ).astype(np.float32, copy=False)

    if run_resolution_profile:
        middle_profile = discover_cpm_resolution_profile(graph, config)
    else:
        middle_profile = pd.DataFrame()
    middle_sweep = run_cpm_resolution_sweep(
        graph,
        resolutions=config.middle_resolutions,
        seeds=config.middle_seeds,
        n_iterations=config.middle_iterations,
        small_community_size=config.small_community_size,
        progress=progress,
        description="Middle CPM sweep",
    )
    middle_sweep.stability = score_middle_partition_candidates(
        middle_sweep.stability,
        config,
    )
    middle_selection = select_middle_partition(middle_sweep.stability, config)
    middle_sweep.stability.loc[
        np.isclose(
            middle_sweep.stability["resolution"],
            float(middle_selection["resolution"]),
        )
        & (middle_sweep.stability["medoid_seed"] == int(middle_selection["medoid_seed"])),
        "selected",
    ] = True
    middle_raw = selected_membership(middle_sweep, middle_selection)
    middle_resolution = float(middle_selection["resolution"])
    middle_assignment_stability = aligned_assignment_stability(
        middle_raw,
        [middle_sweep.memberships[(middle_resolution, seed)] for seed in config.middle_seeds],
    )
    middle_labels, _ = relabel_by_size(middle_raw)

    aggregate_graph, aggregate_node_sizes, _ = aggregate_partition_graph(
        edges,
        middle_labels,
    )
    region_resolutions = tuple(
        float(middle_selection["resolution"]) * multiplier
        for multiplier in config.region_resolution_multipliers
    )
    region_sweep = run_cpm_resolution_sweep(
        aggregate_graph,
        resolutions=region_resolutions,
        seeds=config.region_seeds,
        n_iterations=config.region_iterations,
        small_community_size=1,
        node_sizes=aggregate_node_sizes,
        progress=progress,
        description="Region CPM sweep",
    )
    region_sweep.stability = add_region_song_size_metrics(
        region_sweep,
        aggregate_node_sizes,
    )
    region_sweep.stability = score_region_partition_candidates(
        region_sweep.stability,
        config=config,
    )
    region_selection = select_region_partition(
        region_sweep.stability,
        config=config,
    )
    region_sweep.stability.loc[
        np.isclose(
            region_sweep.stability["resolution"],
            float(region_selection["resolution"]),
        )
        & (region_sweep.stability["medoid_seed"] == int(region_selection["medoid_seed"])),
        "selected",
    ] = True
    middle_to_region_raw = selected_membership(
        region_sweep,
        region_selection,
    )
    region_resolution = float(region_selection["resolution"])
    middle_region_stability = aligned_assignment_stability(
        middle_to_region_raw,
        [region_sweep.memberships[(region_resolution, seed)] for seed in config.region_seeds],
        sample_weights=aggregate_node_sizes,
    )
    region_assignment_stability = middle_region_stability[middle_labels]
    region_song_raw = middle_to_region_raw[middle_labels]
    region_labels, region_order = relabel_by_size(region_song_raw)
    region_mapping = region_order.set_index("old_id")["new_id"].to_dict()
    middle_to_region = np.asarray(
        [region_mapping[int(value)] for value in middle_to_region_raw],
        dtype=np.int32,
    )
    if not np.array_equal(region_labels, middle_to_region[middle_labels]):
        raise RuntimeError("Region relabeling lost strict middle-parent nesting.")

    (
        neighborhood_labels,
        neighborhood_assignment_stability,
        neighborhood_diagnostics,
        neighborhood_selections,
    ) = build_adaptive_neighborhoods(
        graph,
        middle_labels,
        normalized_embeddings=normalized_embeddings,
        topic_shares=topic_shares,
        middle_resolution=middle_resolution,
        config=config,
        progress=progress,
    )
    membership = build_song_hierarchy_membership(
        song_index,
        region_labels=region_labels,
        middle_labels=middle_labels,
        neighborhood_labels=neighborhood_labels,
        region_stability=region_assignment_stability,
        community_stability=middle_assignment_stability,
        neighborhood_stability=neighborhood_assignment_stability,
    )
    nodes, hierarchy_edges = hierarchy_structure_frames(
        membership,
        middle_selection=middle_selection,
        region_selection=region_selection,
        neighborhood_selections=neighborhood_selections,
    )
    interpretability = analyze_hierarchy_interpretability(
        corpus=corpus,
        membership=membership,
        edges=edges,
        embeddings=embeddings,
        topic_shares=topic_shares,
        topic_terms=topic_terms,
        hierarchy_nodes=nodes,
        config=interpretability_config,
    )
    nodes = nodes.drop(columns=["size"]).merge(
        interpretability.node_metrics[
            [
                "node_id",
                "community_size",
                "term_label",
                "embedding_cohesion_mean",
                "conductance",
                "internal_strength_fraction",
                "silhouette_estimate",
                "artist_count",
                "dominant_artist",
                "dominant_artist_share",
            ]
        ],
        on="node_id",
        how="left",
        validate="one_to_one",
    )
    nodes = nodes.rename(columns={"community_size": "size"})

    baseline_comparison: dict[str, Any] = {}
    if baseline_membership is not None:
        baseline = baseline_membership.copy()
        baseline["doc_id"] = baseline["doc_id"].astype(str)
        baseline = baseline.set_index("doc_id").loc[song_ids]
        baseline_labels = baseline["community_id"].to_numpy(dtype=np.int32)
        baseline_comparison = {
            "baseline": "RBConfiguration resolution 1.0",
            "baseline_communities": int(len(np.unique(baseline_labels))),
            "middle_vs_baseline_ari": adjusted_rand(
                middle_labels,
                baseline_labels,
            ),
            "middle_vs_baseline_nvi": variation_of_information(
                middle_labels,
                baseline_labels,
                normalized=True,
            ),
        }

    split_count = int((neighborhood_selections["split_status"] == "split").sum())
    run_summary = {
        "created_at": utc_now_iso(),
        "songs": int(len(membership)),
        "graph_edges": int(len(edges)),
        "regions": int(membership["region_id"].nunique()),
        "communities": int(membership["community_id"].nunique()),
        "neighborhoods": int(membership["neighborhood_id"].nunique()),
        "split_communities": split_count,
        "terminal_middle_communities": int(len(neighborhood_selections) - split_count),
        "middle_resolution": float(middle_selection["resolution"]),
        "middle_seed": int(middle_selection["medoid_seed"]),
        "middle_seed_ari": float(middle_selection["median_seed_ari"]),
        "middle_seed_nvi": float(middle_selection["median_seed_nvi"]),
        "region_resolution": float(region_selection["resolution"]),
        "region_seed": int(region_selection["medoid_seed"]),
        "region_seed_ari": float(region_selection["median_seed_ari"]),
        "region_seed_nvi": float(region_selection["median_seed_nvi"]),
        "mean_region_assignment_stability": float(membership["region_assignment_stability"].mean()),
        "mean_community_assignment_stability": float(
            membership["community_assignment_stability"].mean()
        ),
        "mean_neighborhood_assignment_stability": float(
            membership["neighborhood_assignment_stability"].mean()
        ),
        "strict_nesting": True,
        "baseline_comparison": baseline_comparison,
        "config": asdict(config),
        "silhouette": interpretability.silhouette_summary,
    }
    web_payload = build_hierarchy_web_payload(
        membership=membership,
        nodes=nodes,
        interpretability=interpretability,
        run_summary=run_summary,
    )
    return HierarchicalCommunityResult(
        song_membership=membership,
        hierarchy_nodes=nodes,
        hierarchy_edges=hierarchy_edges,
        middle_profile=middle_profile,
        middle_sweep=middle_sweep,
        region_sweep=region_sweep,
        neighborhood_diagnostics=neighborhood_diagnostics,
        interpretability=interpretability,
        web_payload=web_payload,
        run_summary=run_summary,
    )


def save_hierarchical_community_artifacts(
    output_dir: str | Path,
    result: HierarchicalCommunityResult,
) -> dict[str, Path]:
    """Persist complete experiments, hierarchy tables, and compact web data."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "song_membership": output_dir / "hierarchical_song_membership.parquet",
        "hierarchy_nodes": output_dir / "hierarchy_nodes.parquet",
        "hierarchy_edges": output_dir / "hierarchy_edges.parquet",
        "middle_profile": output_dir / "middle_resolution_profile.parquet",
        "middle_runs": output_dir / "middle_resolution_runs.parquet",
        "middle_stability": output_dir / "middle_resolution_stability.parquet",
        "middle_memberships": output_dir / "middle_resolution_memberships.npz",
        "region_runs": output_dir / "region_resolution_runs.parquet",
        "region_stability": output_dir / "region_resolution_stability.parquet",
        "region_memberships": output_dir / "region_resolution_memberships.npz",
        "neighborhood_diagnostics": output_dir / "neighborhood_split_diagnostics.parquet",
        "node_metrics": output_dir / "hierarchy_node_metrics.parquet",
        "terms": output_dir / "hierarchy_terms.parquet",
        "nmf_topics": output_dir / "hierarchy_nmf_topics.parquet",
        "representatives": output_dir / "hierarchy_representative_songs.parquet",
        "boundaries": output_dir / "hierarchy_boundary_songs.parquet",
        "graphml": output_dir / "hierarchical_communities.graphml",
        "summary": output_dir / "hierarchy_summary.json",
        "web_hierarchy": output_dir / "stanlyric_hierarchy.json",
    }
    _write_parquet(result.song_membership, paths["song_membership"])
    _write_parquet(result.hierarchy_nodes, paths["hierarchy_nodes"])
    _write_parquet(result.hierarchy_edges, paths["hierarchy_edges"])
    _write_parquet(result.middle_profile, paths["middle_profile"])
    _write_parquet(result.middle_sweep.runs, paths["middle_runs"])
    _write_parquet(result.middle_sweep.stability, paths["middle_stability"])
    _write_membership_archive(
        paths["middle_memberships"],
        result.middle_sweep.memberships,
    )
    _write_parquet(result.region_sweep.runs, paths["region_runs"])
    _write_parquet(result.region_sweep.stability, paths["region_stability"])
    _write_membership_archive(
        paths["region_memberships"],
        result.region_sweep.memberships,
    )
    _write_parquet(
        result.neighborhood_diagnostics,
        paths["neighborhood_diagnostics"],
    )
    _write_parquet(
        result.interpretability.node_metrics,
        paths["node_metrics"],
    )
    _write_parquet(result.interpretability.terms, paths["terms"])
    _write_parquet(result.interpretability.nmf_topics, paths["nmf_topics"])
    _write_parquet(
        result.interpretability.representative_songs,
        paths["representatives"],
    )
    _write_parquet(
        result.interpretability.boundary_songs,
        paths["boundaries"],
    )
    _write_hierarchy_graphml(
        result.hierarchy_nodes,
        result.hierarchy_edges,
        paths["graphml"],
    )
    with paths["summary"].open("w", encoding="utf-8") as handle:
        json.dump(result.run_summary, handle, indent=2, sort_keys=True)
        handle.write("\n")
    with paths["web_hierarchy"].open("w", encoding="utf-8") as handle:
        json.dump(
            result.web_payload,
            handle,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        handle.write("\n")
    return paths


def _write_membership_archive(
    path: Path,
    memberships: dict[tuple[float, int], np.ndarray],
) -> None:
    arrays = {}
    metadata = []
    for index, ((resolution, seed), labels) in enumerate(sorted(memberships.items())):
        key = f"partition_{index:03d}"
        arrays[key] = np.asarray(labels, dtype=np.int32)
        metadata.append(
            {
                "key": key,
                "resolution": float(resolution),
                "seed": int(seed),
            }
        )
    arrays["metadata_json"] = np.asarray(json.dumps(metadata))
    np.savez_compressed(path, **arrays)


def _write_hierarchy_graphml(
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    path: Path,
) -> None:
    import networkx as nx

    graph = nx.DiGraph()
    for row in nodes.itertuples(index=False):
        attributes = {}
        for column, value in row._asdict().items():
            if column in {"node_id", "parent_node_id"} or pd.isna(value):
                continue
            attributes[column] = (
                bool(value)
                if isinstance(value, (bool, np.bool_))
                else value.item()
                if isinstance(value, np.generic)
                else value
            )
        graph.add_node(str(row.node_id), **attributes)
    for row in edges.itertuples(index=False):
        graph.add_edge(str(row.parent_node_id), str(row.child_node_id))
    nx.write_graphml(graph, path)


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    pq.write_table(table, path)
