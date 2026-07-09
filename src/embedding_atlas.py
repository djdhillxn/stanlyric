"""Projection, diagnostics, and web export for the StanLyric embedding atlas."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import trustworthiness
from sklearn.neighbors import NearestNeighbors


WEB_SCHEMA_VERSION = 1
COORDINATE_QUANTIZATION = 30_000


@dataclass(frozen=True)
class EmbeddingProjectionConfig:
    """Controls the reproducible 3D UMAP projection and its evaluation."""

    n_components: int = 3
    n_neighbors: int = 30
    min_dist: float = 0.12
    metric: str = "cosine"
    random_state: int = 42
    n_epochs: int | None = None
    n_jobs: int = 1
    low_memory: bool = True
    evaluation_sample_size: int = 2_500
    evaluation_neighbors: int = 15


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def fit_projection_models(
    embeddings: np.ndarray,
    config: EmbeddingProjectionConfig | None = None,
) -> tuple[np.ndarray, Any, np.ndarray, PCA]:
    """Fit 3D UMAP plus a 3D PCA baseline over the same embedding matrix."""
    config = config or EmbeddingProjectionConfig()
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f"Expected a 2D embedding matrix, got shape {matrix.shape}.")
    if config.n_components != 3:
        raise ValueError("The browser atlas currently requires exactly 3 components.")

    try:
        import umap
    except ImportError as exc:
        raise ImportError(
            "The embedding atlas requires umap-learn. Install the project requirements."
        ) from exc

    umap_model = umap.UMAP(
        n_components=config.n_components,
        n_neighbors=config.n_neighbors,
        min_dist=config.min_dist,
        metric=config.metric,
        random_state=config.random_state,
        n_epochs=config.n_epochs,
        n_jobs=config.n_jobs,
        low_memory=config.low_memory,
        verbose=True,
    )
    umap_coordinates = np.asarray(
        umap_model.fit_transform(matrix),
        dtype=np.float32,
    )

    pca_model = PCA(
        n_components=config.n_components,
        svd_solver="randomized",
        random_state=config.random_state,
    )
    pca_coordinates = np.asarray(
        pca_model.fit_transform(matrix),
        dtype=np.float32,
    )
    return umap_coordinates, umap_model, pca_coordinates, pca_model


def projection_diagnostics(
    embeddings: np.ndarray,
    umap_coordinates: np.ndarray,
    pca_coordinates: np.ndarray,
    pca_model: PCA,
    config: EmbeddingProjectionConfig | None = None,
) -> dict[str, Any]:
    """Measure local fidelity and report PCA's literal explained variance."""
    config = config or EmbeddingProjectionConfig()
    matrix = np.asarray(embeddings, dtype=np.float32)
    umap_coordinates = np.asarray(umap_coordinates, dtype=np.float32)
    pca_coordinates = np.asarray(pca_coordinates, dtype=np.float32)
    if not (
        len(matrix) == len(umap_coordinates) == len(pca_coordinates)
        and umap_coordinates.shape[1] == pca_coordinates.shape[1] == 3
    ):
        raise ValueError("Embedding and projection row counts or dimensions do not match.")

    sample_size = min(config.evaluation_sample_size, len(matrix))
    rng = np.random.default_rng(config.random_state)
    sample_indices = np.sort(rng.choice(len(matrix), size=sample_size, replace=False))
    original_sample = matrix[sample_indices]
    umap_sample = umap_coordinates[sample_indices]
    pca_sample = pca_coordinates[sample_indices]
    neighbor_count = min(config.evaluation_neighbors, sample_size - 1)

    umap_trustworthiness = trustworthiness(
        original_sample,
        umap_sample,
        n_neighbors=neighbor_count,
        metric=config.metric,
    )
    pca_trustworthiness = trustworthiness(
        original_sample,
        pca_sample,
        n_neighbors=neighbor_count,
        metric=config.metric,
    )
    umap_overlap = mean_neighbor_overlap(
        original_sample,
        umap_sample,
        n_neighbors=neighbor_count,
        original_metric=config.metric,
    )
    pca_overlap = mean_neighbor_overlap(
        original_sample,
        pca_sample,
        n_neighbors=neighbor_count,
        original_metric=config.metric,
    )
    pca_ratios = [float(value) for value in pca_model.explained_variance_ratio_]

    return {
        "created_at": utc_now_iso(),
        "corpus_rows": int(len(matrix)),
        "input_dimensions": int(matrix.shape[1]),
        "output_dimensions": 3,
        "evaluation_sample_size": int(sample_size),
        "evaluation_neighbors": int(neighbor_count),
        "umap": {
            "trustworthiness": float(umap_trustworthiness),
            "mean_neighbor_overlap": float(umap_overlap),
            "explained_variance": None,
            "explained_variance_note": (
                "UMAP is nonlinear, so PCA-style explained variance is not defined."
            ),
        },
        "pca": {
            "trustworthiness": float(pca_trustworthiness),
            "mean_neighbor_overlap": float(pca_overlap),
            "explained_variance_ratio": pca_ratios,
            "cumulative_explained_variance_ratio": float(sum(pca_ratios)),
        },
        "projection_config": asdict(config),
    }


def mean_neighbor_overlap(
    original: np.ndarray,
    projected: np.ndarray,
    *,
    n_neighbors: int,
    original_metric: str = "cosine",
) -> float:
    """Return mean top-k neighbor-set overlap between original and projected spaces."""
    if n_neighbors < 1:
        raise ValueError("n_neighbors must be at least 1.")
    query_neighbors = min(n_neighbors + 1, len(original))
    original_neighbors = NearestNeighbors(
        n_neighbors=query_neighbors,
        metric=original_metric,
        algorithm="brute" if original_metric == "cosine" else "auto",
        n_jobs=-1,
    ).fit(original)
    projected_neighbors = NearestNeighbors(
        n_neighbors=query_neighbors,
        metric="euclidean",
        n_jobs=-1,
    ).fit(projected)
    original_indices = original_neighbors.kneighbors(
        original,
        return_distance=False,
    )
    projected_indices = projected_neighbors.kneighbors(
        projected,
        return_distance=False,
    )

    overlaps = []
    for row_index, (original_row, projected_row) in enumerate(
        zip(original_indices, projected_indices)
    ):
        original_set = set(int(value) for value in original_row if value != row_index)
        projected_set = set(int(value) for value in projected_row if value != row_index)
        overlaps.append(len(original_set & projected_set) / n_neighbors)
    return float(np.mean(overlaps))


def umap_graph_edge_frame(
    umap_model: Any,
    index: pd.DataFrame,
    *,
    min_weight: float = 0.0,
) -> pd.DataFrame:
    """Convert UMAP's symmetric fuzzy neighborhood graph to an undirected edge list."""
    graph = umap_model.graph_.tocoo()
    mask = (graph.row < graph.col) & (graph.data > min_weight)
    source = np.asarray(graph.row[mask], dtype=np.int32)
    target = np.asarray(graph.col[mask], dtype=np.int32)
    weights = np.asarray(graph.data[mask], dtype=np.float32)
    if not len(source):
        raise ValueError("No UMAP graph edges survived the weight threshold.")

    doc_ids = index["doc_id"].astype(str).to_numpy()
    return pd.DataFrame(
        {
            "source_row": source,
            "target_row": target,
            "source_doc_id": doc_ids[source],
            "target_doc_id": doc_ids[target],
            "weight": weights,
            "fuzzy_membership": weights,
            "max_similarity": np.full(len(source), np.nan, dtype=np.float32),
            "min_distance": np.full(len(source), np.nan, dtype=np.float32),
            "directed_edge_count": np.full(len(source), 2, dtype=np.int8),
            "edge_source": np.full(
                len(source),
                "umap_fuzzy_simplicial_graph",
                dtype=object,
            ),
        }
    )


def projection_frame(
    index: pd.DataFrame,
    coordinates: np.ndarray,
    membership: pd.DataFrame,
) -> pd.DataFrame:
    """Return row-aligned song metadata, 3D coordinates, and Leiden assignments."""
    coordinates = np.asarray(coordinates, dtype=np.float32)
    if coordinates.shape != (len(index), 3):
        raise ValueError(
            f"Expected coordinates with shape ({len(index)}, 3), got {coordinates.shape}."
        )

    membership_by_row = membership.sort_values("embedding_row", kind="stable")
    if len(membership_by_row) != len(index):
        raise ValueError("Community membership and embedding index row counts differ.")

    frame = index.reset_index(drop=True).copy()
    frame["x"] = coordinates[:, 0]
    frame["y"] = coordinates[:, 1]
    frame["z"] = coordinates[:, 2]
    frame["community_id"] = membership_by_row["community_id"].to_numpy(dtype=np.int32)
    frame["community_rank"] = membership_by_row["community_rank"].to_numpy(dtype=np.int32)
    frame["community_size"] = membership_by_row["community_size"].to_numpy(dtype=np.int32)
    return frame


def build_web_atlas_payload(
    projection: pd.DataFrame,
    community_summary: pd.DataFrame,
    graph_edges: pd.DataFrame,
    diagnostics: dict[str, Any],
    *,
    neighbor_count: int = 6,
) -> dict[str, Any]:
    """Build a compact static payload for the Three.js browser atlas."""
    required = {"doc_id", "title", "artist", "x", "y", "z", "community_id"}
    missing = required - set(projection.columns)
    if missing:
        raise ValueError("Projection is missing columns: " + ", ".join(sorted(missing)))
    if neighbor_count < 1:
        raise ValueError("neighbor_count must be at least 1.")

    coordinates = projection[["x", "y", "z"]].to_numpy(dtype=np.float32)
    centers = (coordinates.min(axis=0) + coordinates.max(axis=0)) / 2.0
    centered = coordinates - centers
    source_scale = float(np.max(np.abs(centered)))
    if source_scale <= 0:
        source_scale = 1.0
    quantized = np.rint(
        np.clip(centered / source_scale, -1.0, 1.0) * COORDINATE_QUANTIZATION
    ).astype(np.int16)

    artists = projection["artist"].fillna("").astype(str)
    artist_values = list(dict.fromkeys(artists.tolist()))
    artist_to_index = {artist: index for index, artist in enumerate(artist_values)}
    artist_indices = artists.map(artist_to_index).to_numpy(dtype=np.int32)

    neighbor_indices, neighbor_weights = strongest_neighbors(
        graph_edges,
        n_rows=len(projection),
        neighbor_count=neighbor_count,
    )
    communities = []
    for row in community_summary.sort_values("community_rank").itertuples(index=False):
        communities.append(
            {
                "id": int(row.community_id),
                "rank": int(row.community_rank),
                "size": int(row.community_size),
                "top_artists": str(row.top_artists),
                "representative_songs": str(row.representative_songs),
            }
        )

    return {
        "schema_version": WEB_SCHEMA_VERSION,
        "generated_at": utc_now_iso(),
        "corpus": {
            "songs": int(len(projection)),
            "artists": int(len(artist_values)),
            "communities": int(len(communities)),
            "embedding_model": "embed-v4.0",
            "embedding_dimensions": int(diagnostics["input_dimensions"]),
        },
        "projection": {
            "method": "UMAP",
            "dimensions": 3,
            "metric": diagnostics["projection_config"]["metric"],
            "parameters": {
                "n_neighbors": diagnostics["projection_config"]["n_neighbors"],
                "min_dist": diagnostics["projection_config"]["min_dist"],
                "random_state": diagnostics["projection_config"]["random_state"],
            },
            "diagnostics": {
                "trustworthiness": diagnostics["umap"]["trustworthiness"],
                "mean_neighbor_overlap": diagnostics["umap"]["mean_neighbor_overlap"],
                "pca_cumulative_explained_variance_ratio": diagnostics["pca"][
                    "cumulative_explained_variance_ratio"
                ],
            },
            "coordinate_encoding": {
                "dtype": "int16",
                "quantization": COORDINATE_QUANTIZATION,
                "source_center": [float(value) for value in centers],
                "source_scale": source_scale,
                "display_extent": 100.0,
            },
        },
        "neighbor_count": int(neighbor_count),
        "communities": communities,
        "artists": artist_values,
        "songs": {
            "doc_ids": projection["doc_id"].fillna("").astype(str).tolist(),
            "titles": projection["title"].fillna("").astype(str).tolist(),
            "artist_indices": artist_indices.tolist(),
            "community_ids": projection["community_id"].astype(int).tolist(),
            "coordinates": quantized.reshape(-1).astype(int).tolist(),
            "neighbor_indices": neighbor_indices.reshape(-1).astype(int).tolist(),
            "neighbor_weights": neighbor_weights.reshape(-1).astype(int).tolist(),
        },
    }


def strongest_neighbors(
    edges: pd.DataFrame,
    *,
    n_rows: int,
    neighbor_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack each node's strongest undirected graph neighbors into fixed-width arrays."""
    forward = edges[["source_row", "target_row", "weight"]].rename(
        columns={"source_row": "row", "target_row": "neighbor"}
    )
    reverse = edges[["target_row", "source_row", "weight"]].rename(
        columns={"target_row": "row", "source_row": "neighbor"}
    )
    directed = pd.concat([forward, reverse], ignore_index=True)
    directed = directed.sort_values(
        ["row", "weight", "neighbor"],
        ascending=[True, False, True],
        kind="stable",
    )
    directed = directed.groupby("row", sort=False).head(neighbor_count)
    directed["slot"] = directed.groupby("row", sort=False).cumcount()

    neighbor_indices = np.full((n_rows, neighbor_count), -1, dtype=np.int32)
    neighbor_weights = np.zeros((n_rows, neighbor_count), dtype=np.uint16)
    rows = directed["row"].to_numpy(dtype=np.int32)
    slots = directed["slot"].to_numpy(dtype=np.int32)
    neighbor_indices[rows, slots] = directed["neighbor"].to_numpy(dtype=np.int32)
    neighbor_weights[rows, slots] = np.rint(
        np.clip(directed["weight"].to_numpy(dtype=float), 0.0, 1.0) * 1000
    ).astype(np.uint16)
    return neighbor_indices, neighbor_weights


def save_embedding_atlas_artifacts(
    output_dir: str | Path,
    *,
    projection: pd.DataFrame,
    diagnostics: dict[str, Any],
    web_payload: dict[str, Any],
) -> dict[str, Path]:
    """Save analysis-friendly projection data and the compact browser payload."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "projection": output_dir / "embedding_projection_3d.parquet",
        "diagnostics": output_dir / "embedding_projection_diagnostics.json",
        "web_atlas": output_dir / "stanlyric_embedding_atlas.json",
    }

    _write_parquet(projection, paths["projection"])
    with paths["diagnostics"].open("w", encoding="utf-8") as f:
        json.dump(diagnostics, f, indent=2, sort_keys=True)
        f.write("\n")
    with paths["web_atlas"].open("w", encoding="utf-8") as f:
        json.dump(web_payload, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    return paths


def _write_parquet(df: pd.DataFrame, path: str | Path) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("Writing embedding-atlas artifacts requires pyarrow.") from exc

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, path)
