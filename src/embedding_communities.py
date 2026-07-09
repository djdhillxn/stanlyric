"""Community detection over dense song embeddings."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

from src.cohere_embeddings import (
    complete_part_indices,
    final_embedding_matrix_path,
    final_index_path,
    load_manifest,
    part_metadata_path,
    part_npz_path,
)


@dataclass(frozen=True)
class EmbeddingKNNGraphConfig:
    """Controls sparse graph construction from dense song embeddings."""

    n_neighbors: int = 30
    metric: str = "cosine"
    symmetrize: str = "mutual"
    min_similarity: float = 0.0
    normalize_vectors: bool = True
    n_jobs: int = -1


@dataclass(frozen=True)
class LeidenCommunityConfig:
    """Controls Leiden community detection on the embedding kNN graph."""

    resolution: float = 1.0
    random_state: int = 42
    n_iterations: int = -1
    partition: str = "rb_configuration"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_embedding_artifacts(
    embedding_dir: str | Path,
    mmap_mode: str | None = "r",
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any] | None]:
    """Load the final embedding matrix and row-aligned song index."""
    embedding_dir = Path(embedding_dir)
    matrix_path = final_embedding_matrix_path(embedding_dir)
    index_path = final_index_path(embedding_dir)
    if not matrix_path.exists() or not index_path.exists():
        raise FileNotFoundError(
            "Final embedding artifacts are missing. Expected both "
            f"{matrix_path} and {index_path}. Finish the Cohere run or execute "
            "`python -m scripts.embed_songs_cohere --assemble-only` first."
        )

    embeddings = np.load(matrix_path, mmap_mode=mmap_mode)
    index = _read_parquet(index_path)
    if len(index) != embeddings.shape[0]:
        raise ValueError(
            f"Embedding index has {len(index):,} rows, but matrix has "
            f"{embeddings.shape[0]:,} rows."
        )
    return index, embeddings, load_manifest(embedding_dir)


def load_completed_embedding_parts(
    embedding_dir: str | Path,
    *,
    max_rows: int | None = None,
    max_parts: int | None = None,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any] | None]:
    """Load a row-aligned subset from completed embedding checkpoints.

    This supports exploratory analysis while extraction is still running. Only
    parts with both an embedding file and metadata file are considered.
    """
    if max_rows is not None and max_rows < 1:
        raise ValueError("max_rows must be at least 1 when provided.")
    if max_parts is not None and max_parts < 1:
        raise ValueError("max_parts must be at least 1 when provided.")

    embedding_dir = Path(embedding_dir)
    part_indices = complete_part_indices(embedding_dir)
    if max_parts is not None:
        part_indices = part_indices[:max_parts]
    if not part_indices:
        raise FileNotFoundError(
            f"No completed embedding checkpoint parts found under {embedding_dir}."
        )

    metadata_frames: list[pd.DataFrame] = []
    embedding_matrices: list[np.ndarray] = []
    remaining = max_rows
    dimension: int | None = None

    for part_index in part_indices:
        metadata = _read_parquet(part_metadata_path(embedding_dir, part_index))
        with np.load(part_npz_path(embedding_dir, part_index)) as data:
            matrix = np.asarray(data["embeddings"], dtype=np.float32)

        if matrix.ndim != 2:
            raise ValueError(
                f"Embedding part {part_index} must be 2D, got shape {matrix.shape}."
            )
        if len(metadata) != matrix.shape[0]:
            raise ValueError(
                f"Part {part_index} has {len(metadata):,} metadata rows but "
                f"{matrix.shape[0]:,} embedding rows."
            )
        if dimension is None:
            dimension = int(matrix.shape[1])
        elif matrix.shape[1] != dimension:
            raise ValueError(
                f"Part {part_index} has dimension {matrix.shape[1]}, expected {dimension}."
            )

        rows_to_take = len(metadata) if remaining is None else min(len(metadata), remaining)
        if rows_to_take:
            metadata_frames.append(metadata.iloc[:rows_to_take].copy())
            embedding_matrices.append(matrix[:rows_to_take].copy())
        if remaining is not None:
            remaining -= rows_to_take
            if remaining == 0:
                break

    if not embedding_matrices:
        raise ValueError("No embedding rows were selected from the completed parts.")

    index = pd.concat(metadata_frames, ignore_index=True)
    embeddings = np.vstack(embedding_matrices).astype(np.float32, copy=False)
    index["embedding_global_row"] = range(len(index))
    try:
        manifest = load_manifest(embedding_dir)
    except (json.JSONDecodeError, OSError):
        # The embedding writer may be replacing the manifest at this instant;
        # provenance is optional for a read-only checkpoint smoke test.
        manifest = None
    return index, embeddings, manifest


def prepare_embedding_matrix(
    embeddings: np.ndarray,
    config: EmbeddingKNNGraphConfig | None = None,
) -> np.ndarray:
    """Return an in-memory float32 matrix ready for nearest-neighbor search."""
    config = config or EmbeddingKNNGraphConfig()
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f"Expected a 2D embedding matrix, got shape {matrix.shape}.")
    if config.normalize_vectors:
        matrix = normalize(matrix, norm="l2", copy=True).astype(np.float32, copy=False)
    return matrix


def build_knn_edge_frame(
    embeddings: np.ndarray,
    index: pd.DataFrame,
    config: EmbeddingKNNGraphConfig | None = None,
) -> pd.DataFrame:
    """Build a weighted undirected kNN edge list from song embeddings."""
    config = config or EmbeddingKNNGraphConfig()
    if config.n_neighbors < 1:
        raise ValueError("n_neighbors must be at least 1.")
    if config.symmetrize not in {"mutual", "union"}:
        raise ValueError("symmetrize must be either 'mutual' or 'union'.")
    if len(index) != embeddings.shape[0]:
        raise ValueError("Embedding matrix and song index row counts do not match.")

    n_rows = embeddings.shape[0]
    n_query_neighbors = min(config.n_neighbors + 1, n_rows)
    model = NearestNeighbors(
        n_neighbors=n_query_neighbors,
        metric=config.metric,
        algorithm="brute" if config.metric == "cosine" else "auto",
        n_jobs=config.n_jobs,
    )
    model.fit(embeddings)
    distances, neighbors = model.kneighbors(embeddings, return_distance=True)

    source_rows = []
    target_rows = []
    distance_rows = []
    for source_index, (row_neighbors, row_distances) in enumerate(zip(neighbors, distances)):
        kept = 0
        for target_index, distance in zip(row_neighbors, row_distances):
            if source_index == target_index:
                continue
            source_rows.append(source_index)
            target_rows.append(int(target_index))
            distance_rows.append(float(distance))
            kept += 1
            if kept >= config.n_neighbors:
                break

    directed = pd.DataFrame(
        {
            "source_row_directed": np.asarray(source_rows, dtype=np.int32),
            "target_row_directed": np.asarray(target_rows, dtype=np.int32),
            "distance": np.asarray(distance_rows, dtype=np.float32),
        }
    )
    if directed.empty:
        raise ValueError("Nearest-neighbor search produced no edges.")

    if config.metric == "cosine":
        directed["similarity"] = 1.0 - directed["distance"].astype(float)
    else:
        directed["similarity"] = 1.0 / (1.0 + directed["distance"].astype(float))
    directed = directed[directed["similarity"] >= config.min_similarity].copy()
    if directed.empty:
        raise ValueError(
            "No kNN edges survived min_similarity. Lower the threshold or increase neighbors."
        )

    directed["source_row"] = np.minimum(
        directed["source_row_directed"],
        directed["target_row_directed"],
    )
    directed["target_row"] = np.maximum(
        directed["source_row_directed"],
        directed["target_row_directed"],
    )
    grouped = (
        directed.groupby(["source_row", "target_row"], as_index=False)
        .agg(
            weight=("similarity", "mean"),
            max_similarity=("similarity", "max"),
            min_distance=("distance", "min"),
            directed_edge_count=("similarity", "size"),
        )
    )
    if config.symmetrize == "mutual":
        grouped = grouped[grouped["directed_edge_count"] >= 2].copy()
    if grouped.empty:
        raise ValueError(
            "Symmetrization produced no edges. Use --symmetrize union or increase neighbors."
        )

    doc_ids = index["doc_id"].astype(str).to_numpy()
    grouped["source_doc_id"] = doc_ids[grouped["source_row"].to_numpy()]
    grouped["target_doc_id"] = doc_ids[grouped["target_row"].to_numpy()]
    return grouped[
        [
            "source_row",
            "target_row",
            "source_doc_id",
            "target_doc_id",
            "weight",
            "max_similarity",
            "min_distance",
            "directed_edge_count",
        ]
    ].reset_index(drop=True)


def build_igraph(index: pd.DataFrame, edges: pd.DataFrame) -> Any:
    """Build a weighted igraph object from a row-indexed edge list."""
    try:
        import igraph as ig
    except ImportError as exc:
        raise ImportError(
            "Leiden community detection requires igraph. Install dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from exc

    graph = ig.Graph(n=len(index), directed=False)
    graph.add_edges(
        list(zip(edges["source_row"].astype(int), edges["target_row"].astype(int)))
    )
    graph.es["weight"] = edges["weight"].astype(float).tolist()
    for column in ["doc_id", "title", "artist"]:
        if column in index:
            graph.vs[column] = index[column].fillna("").astype(str).tolist()
    return graph


def run_leiden_communities(
    graph: Any,
    config: LeidenCommunityConfig | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Run weighted Leiden community detection and return membership plus metrics."""
    config = config or LeidenCommunityConfig()
    try:
        import leidenalg
    except ImportError as exc:
        raise ImportError(
            "Leiden community detection requires leidenalg. Install dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from exc

    partition_types = {
        "rb_configuration": leidenalg.RBConfigurationVertexPartition,
        "modularity": leidenalg.ModularityVertexPartition,
    }
    if config.partition not in partition_types:
        raise ValueError(
            "Unsupported partition. Choose one of: " + ", ".join(sorted(partition_types))
        )

    kwargs: dict[str, Any] = {
        "weights": "weight",
        "n_iterations": config.n_iterations,
        "seed": config.random_state,
    }
    if config.partition == "rb_configuration":
        kwargs["resolution_parameter"] = config.resolution

    partition = leidenalg.find_partition(
        graph,
        partition_types[config.partition],
        **kwargs,
    )
    membership = np.asarray(partition.membership, dtype=np.int32)
    metrics = {
        "n_communities": int(len(set(partition.membership))),
        "quality": float(partition.quality()),
        "modularity": float(graph.modularity(partition.membership, weights="weight")),
        "largest_community_size": int(max(len(part) for part in partition)),
        "smallest_community_size": int(min(len(part) for part in partition)),
    }
    return membership, metrics


def membership_frame(index: pd.DataFrame, membership: np.ndarray) -> pd.DataFrame:
    """Return song metadata with row-aligned community assignments."""
    if len(index) != len(membership):
        raise ValueError("Index rows and membership length do not match.")
    frame = index.copy()
    frame["embedding_row"] = range(len(frame))
    frame["community_id"] = membership.astype(int)
    size_map = frame["community_id"].value_counts().to_dict()
    frame["community_size"] = frame["community_id"].map(size_map).astype(int)
    rank_map = {
        community_id: rank + 1
        for rank, community_id in enumerate(
            frame.groupby("community_id").size().sort_values(ascending=False).index
        )
    }
    frame["community_rank"] = frame["community_id"].map(rank_map).astype(int)
    return frame.sort_values(
        ["community_rank", "community_id", "artist", "title", "doc_id"],
        kind="stable",
    ).reset_index(drop=True)


def community_summary_frame(
    membership: pd.DataFrame,
    edges: pd.DataFrame,
    embeddings: np.ndarray,
    top_songs: int = 8,
    top_artists: int = 8,
) -> pd.DataFrame:
    """Summarize sizes, graph density, artists, and representative songs."""
    row_to_community = membership.set_index("embedding_row")["community_id"].to_dict()
    edge_work = edges.copy()
    edge_work["source_community"] = edge_work["source_row"].map(row_to_community)
    edge_work["target_community"] = edge_work["target_row"].map(row_to_community)
    internal = edge_work[edge_work["source_community"] == edge_work["target_community"]]
    internal_stats = internal.groupby("source_community").agg(
        internal_edges=("weight", "size"),
        mean_internal_weight=("weight", "mean"),
    )

    rows = []
    for community_id, group in membership.groupby("community_id", sort=False):
        group = group.sort_values(["artist", "title", "doc_id"], kind="stable")
        row_indices = group["embedding_row"].to_numpy(dtype=int)
        vectors = np.asarray(embeddings[row_indices], dtype=np.float32)
        centroid = vectors.mean(axis=0)
        centroid_norm = np.linalg.norm(centroid)
        if centroid_norm > 0:
            centroid = centroid / centroid_norm
        similarities = vectors @ centroid
        representative_order = np.argsort(-similarities)[:top_songs]
        representative_songs = [
            _format_song_row(group.iloc[int(position)])
            for position in representative_order
        ]
        artist_counts = group["artist"].fillna("").astype(str).value_counts().head(top_artists)
        internal_edge_count = int(
            internal_stats.loc[community_id, "internal_edges"]
            if community_id in internal_stats.index
            else 0
        )
        possible_edges = len(group) * (len(group) - 1) / 2
        rows.append(
            {
                "community_id": int(community_id),
                "community_rank": int(group["community_rank"].iloc[0]),
                "community_size": int(len(group)),
                "internal_edges": internal_edge_count,
                "internal_density": (
                    float(internal_edge_count / possible_edges) if possible_edges else 0.0
                ),
                "mean_internal_weight": (
                    float(internal_stats.loc[community_id, "mean_internal_weight"])
                    if community_id in internal_stats.index
                    else math.nan
                ),
                "top_artists": "; ".join(
                    f"{artist} ({count})" for artist, count in artist_counts.items() if artist
                ),
                "representative_songs": "; ".join(representative_songs),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["community_rank", "community_id"],
        kind="stable",
    ).reset_index(drop=True)


def community_graph_edge_frame(membership: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    """Aggregate song-level edges into a smaller community-level graph."""
    row_to_community = membership.set_index("embedding_row")["community_id"].to_dict()
    row_to_rank = membership.set_index("embedding_row")["community_rank"].to_dict()
    work = edges.copy()
    work["source_community"] = work["source_row"].map(row_to_community).astype(int)
    work["target_community"] = work["target_row"].map(row_to_community).astype(int)
    external = work[work["source_community"] != work["target_community"]].copy()
    if external.empty:
        return pd.DataFrame(
            columns=[
                "source_community",
                "target_community",
                "source_community_rank",
                "target_community_rank",
                "edge_count",
                "mean_weight",
                "total_weight",
                "max_weight",
            ]
        )

    left = np.minimum(external["source_community"], external["target_community"])
    right = np.maximum(external["source_community"], external["target_community"])
    external["source_community"] = left
    external["target_community"] = right
    result = (
        external.groupby(["source_community", "target_community"], as_index=False)
        .agg(
            edge_count=("weight", "size"),
            mean_weight=("weight", "mean"),
            total_weight=("weight", "sum"),
            max_weight=("weight", "max"),
        )
        .sort_values(["total_weight", "edge_count"], ascending=[False, False])
        .reset_index(drop=True)
    )
    community_to_rank = {
        int(row.community_id): int(row.community_rank)
        for row in membership[["community_id", "community_rank"]]
        .drop_duplicates()
        .itertuples(index=False)
    }
    result["source_community_rank"] = result["source_community"].map(community_to_rank)
    result["target_community_rank"] = result["target_community"].map(community_to_rank)
    return result[
        [
            "source_community",
            "target_community",
            "source_community_rank",
            "target_community_rank",
            "edge_count",
            "mean_weight",
            "total_weight",
            "max_weight",
        ]
    ]


def save_embedding_community_artifacts(
    output_dir: str | Path,
    *,
    edges: pd.DataFrame,
    membership: pd.DataFrame,
    summary: pd.DataFrame,
    community_edges: pd.DataFrame,
    graph_metrics: dict[str, Any],
    knn_config: EmbeddingKNNGraphConfig,
    leiden_config: LeidenCommunityConfig,
    embedding_dir: str | Path,
    embedding_manifest: dict[str, Any] | None,
    write_song_graphml: bool = False,
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "song_edges": output_dir / "embedding_knn_edges.parquet",
        "song_membership": output_dir / "leiden_song_communities.parquet",
        "community_summary": output_dir / "leiden_community_summary.csv",
        "community_edges": output_dir / "leiden_community_edges.parquet",
        "config": output_dir / "leiden_embedding_community_config.json",
    }
    _write_parquet(edges, paths["song_edges"])
    _write_parquet(membership, paths["song_membership"])
    summary.to_csv(paths["community_summary"], index=False)
    _write_parquet(community_edges, paths["community_edges"])

    config = {
        "created_at": utc_now_iso(),
        "embedding_dir": str(embedding_dir),
        "embedding_manifest": embedding_manifest,
        "knn_config": asdict(knn_config),
        "leiden_config": asdict(leiden_config),
        "graph_metrics": graph_metrics,
        "artifacts": {key: str(path) for key, path in paths.items() if key != "config"},
    }
    with paths["config"].open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, sort_keys=True)
        f.write("\n")

    community_graphml = output_dir / "leiden_community_graph.graphml"
    write_community_graphml(summary, community_edges, community_graphml)
    paths["community_graphml"] = community_graphml

    if write_song_graphml:
        song_graphml = output_dir / "embedding_song_knn_graph.graphml"
        graph = build_igraph(membership.sort_values("embedding_row"), edges)
        graph.vs["community_id"] = (
            membership.sort_values("embedding_row")["community_id"].astype(int).tolist()
        )
        graph.write_graphml(str(song_graphml))
        paths["song_graphml"] = song_graphml

    return paths


def write_community_graphml(
    summary: pd.DataFrame,
    community_edges: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    try:
        import igraph as ig
    except ImportError as exc:
        raise ImportError(
            "Writing GraphML requires igraph. Install dependencies with "
            "`python -m pip install -r requirements.txt`."
        ) from exc

    output_path = Path(output_path)
    communities = summary.sort_values("community_id").reset_index(drop=True)
    community_to_row = {
        int(community_id): row
        for row, community_id in enumerate(communities["community_id"].astype(int))
    }
    graph = ig.Graph(n=len(communities), directed=False)
    if not community_edges.empty:
        graph.add_edges(
            [
                (
                    community_to_row[int(row.source_community)],
                    community_to_row[int(row.target_community)],
                )
                for row in community_edges.itertuples(index=False)
            ]
        )
        graph.es["weight"] = community_edges["total_weight"].astype(float).tolist()
        graph.es["edge_count"] = community_edges["edge_count"].astype(int).tolist()
        graph.es["mean_weight"] = community_edges["mean_weight"].astype(float).tolist()

    for column in [
        "community_id",
        "community_rank",
        "community_size",
        "top_artists",
        "representative_songs",
    ]:
        graph.vs[column] = communities[column].fillna("").astype(str).tolist()
    graph.write_graphml(str(output_path))
    return output_path


def _format_song_row(row: pd.Series) -> str:
    title = str(row.get("title", "")).strip()
    artist = str(row.get("artist", "")).strip()
    if title and artist:
        return f"{artist} - {title}"
    return title or artist or str(row.get("doc_id", ""))


def _write_parquet(df: pd.DataFrame, path: str | Path) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("Writing community artifacts requires pyarrow.") from exc

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, path)


def _read_parquet(path: str | Path) -> pd.DataFrame:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("Reading embedding artifacts requires pyarrow.") from exc

    return pq.read_table(path).to_pandas()
