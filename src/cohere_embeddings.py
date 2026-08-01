"""Utilities for building resumable Cohere song embedding artifacts."""


import hashlib
import json
import math
import re
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.records import SimpleRecord, asdict

SCHEMA_VERSION = 1
DEFAULT_MODEL = "embed-v4.0"
DEFAULT_INPUT_TYPE = "clustering"
DEFAULT_EMBEDDING_TYPE = "float"
DEFAULT_OUTPUT_DIMENSION = 1024
DEFAULT_BATCH_SIZE = 96
DEFAULT_INPUTS_PER_MINUTE = 1900
DEFAULT_TOKENS_PER_MINUTE = 0
DEFAULT_CHARS_PER_TOKEN = 4.0
DEFAULT_CHECKPOINT_BATCHES = 10
COMPLETE_PART_STATUS = "complete"


class SongEmbeddingTextConfig(SimpleRecord):
    """Controls the compact text sent to the embedding model for each song."""

    _fields = ("include_title_artist", "max_chars", "normalize_whitespace")
    _defaults = {
        "include_title_artist": True,
        "max_chars": 6000,
        "normalize_whitespace": True,
    }


class CohereEmbeddingConfig(SimpleRecord):
    """Cohere Embed API settings used for a run."""

    _fields = ("model", "input_type", "embedding_type", "output_dimension")
    _defaults = {
        "model": DEFAULT_MODEL,
        "input_type": DEFAULT_INPUT_TYPE,
        "embedding_type": DEFAULT_EMBEDDING_TYPE,
        "output_dimension": DEFAULT_OUTPUT_DIMENSION,
    }


def utc_now_iso():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def estimate_embedding_bytes(n_rows, output_dimension, dtype="float32"):
    return int(n_rows) * int(output_dimension) * np.dtype(dtype).itemsize


def human_bytes(num_bytes):
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(num_bytes)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} {unit}"
        value /= 1024
    return f"{value:.1f} TB"


def estimate_api_calls(n_rows, batch_size=DEFAULT_BATCH_SIZE):
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    return math.ceil(n_rows / batch_size)


def estimate_text_tokens(
    text,
    chars_per_token=DEFAULT_CHARS_PER_TOKEN,
):
    """Approximate API token load without adding a tokenizer dependency."""
    if chars_per_token <= 0:
        raise ValueError("chars_per_token must be positive.")
    return max(1, math.ceil(len(str(text)) / chars_per_token))


def estimate_batch_tokens(
    texts,
    chars_per_token=DEFAULT_CHARS_PER_TOKEN,
):
    return sum(estimate_text_tokens(text, chars_per_token) for text in texts)


def estimate_minimum_minutes(
    n_rows,
    inputs_per_minute=DEFAULT_INPUTS_PER_MINUTE,
):
    if inputs_per_minute <= 0:
        return None
    return n_rows / inputs_per_minute


def _clean_text(value, normalize_whitespace=True):
    text = "" if value is None else str(value)
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if normalize_whitespace:
        text = re.sub(r"[ \t\f\v]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def make_song_embedding_text(
    row,
    config=None,
):
    """Build the text payload for one song.

    The title and artist prefix gives the clustering model useful metadata while
    the lyric text remains the dominant signal.
    """
    config = config or SongEmbeddingTextConfig()
    getter = row.get if isinstance(row, dict) else row.get
    lyrics = _clean_text(getter("lyrics", ""), config.normalize_whitespace)

    parts = []
    if config.include_title_artist:
        title = _clean_text(getter("title", ""), config.normalize_whitespace)
        artist = _clean_text(getter("artist", ""), config.normalize_whitespace)
        if title:
            parts.append(f"Title: {title}")
        if artist:
            parts.append(f"Artist: {artist}")
        parts.append("Lyrics:")

    parts.append(lyrics)
    text = "\n".join(part for part in parts if part != "")
    if config.max_chars and len(text) > config.max_chars:
        text = text[: config.max_chars].rstrip()
    return text


def build_embedding_inputs(
    corpus,
    text_config=None,
):
    """Return doc metadata plus the text payload to embed."""
    required = {"doc_id", "title", "artist", "lyrics"}
    missing = required - set(corpus.columns)
    if missing:
        raise ValueError(
            "Embedding inputs require corpus columns: "
            + ", ".join(sorted(required))
            + f". Missing: {', '.join(sorted(missing))}."
        )

    text_config = text_config or SongEmbeddingTextConfig()
    inputs = corpus.copy()
    if "lyrics_char_len" not in inputs:
        inputs["lyrics_char_len"] = inputs["lyrics"].fillna("").astype(str).str.len()

    inputs["embedding_text"] = inputs.apply(
        lambda row: make_song_embedding_text(row, text_config),
        axis=1,
    )
    inputs["embedding_text_char_len"] = inputs["embedding_text"].str.len()
    keep_cols = [
        "doc_id",
        "title",
        "artist",
        "lyrics_char_len",
        "embedding_text_char_len",
        "embedding_text",
    ]
    if "source" in inputs:
        keep_cols.insert(3, "source")
    return inputs[keep_cols].reset_index(drop=True)


def corpus_fingerprint(corpus):
    """Create a stable fingerprint for compatibility checks across reruns."""
    columns = [
        column
        for column in ["doc_id", "title", "artist", "lyrics_char_len"]
        if column in corpus.columns
    ]
    if not columns:
        raise ValueError(
            "Cannot fingerprint corpus without recognizable metadata columns."
        )
    digest = hashlib.sha256()
    for row in corpus[columns].fillna("").itertuples(index=False, name=None):
        digest.update("\x1f".join(map(str, row)).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


class InputsPerMinuteLimiter:
    """Simple sliding-window limiter measured in embedded input texts."""

    def __init__(self, inputs_per_minute=DEFAULT_INPUTS_PER_MINUTE):
        self.inputs_per_minute = int(inputs_per_minute)
        self._events = deque()

    def wait(self, n_inputs):
        if self.inputs_per_minute <= 0:
            return 0.0
        if n_inputs > self.inputs_per_minute:
            raise ValueError(
                f"Batch has {n_inputs} inputs, above limit {self.inputs_per_minute}/minute."
            )

        slept = 0.0
        while True:
            now = time.monotonic()
            while self._events and now - self._events[0][0] >= 60.0:
                self._events.popleft()
            used = sum(count for _, count in self._events)
            if used + n_inputs <= self.inputs_per_minute:
                self._events.append((now, n_inputs))
                return slept

            wait_for = max(60.0 - (now - self._events[0][0]), 0.05)
            time.sleep(wait_for)
            slept += wait_for


def create_cohere_client(api_key=None):
    try:
        import cohere
    except ImportError as exc:
        raise ImportError(
            "Cohere embeddings require the `cohere` package. "
            "Install dependencies with `python -m pip install -r requirements.txt`."
        ) from exc

    if api_key:
        return cohere.ClientV2(api_key=api_key)
    return cohere.ClientV2()


def extract_embeddings_from_response(response, embedding_type):
    container = getattr(response, "embeddings", response)
    embeddings = None

    if isinstance(container, dict):
        embeddings = container.get(embedding_type)
    else:
        embeddings = getattr(container, embedding_type, None)
        if embeddings is None and isinstance(container, list):
            embeddings = container

    if embeddings is None:
        raise ValueError(
            f"Could not find `{embedding_type}` embeddings in Cohere response of "
            f"type {type(container).__name__}."
        )
    return embeddings


def embed_texts(
    client,
    texts,
    config=None,
):
    """Call Cohere's Embed API for one batch and return a float32 matrix."""
    config = config or CohereEmbeddingConfig()
    kwargs = {
        "model": config.model,
        "input_type": config.input_type,
        "embedding_types": [config.embedding_type],
        "output_dimension": config.output_dimension,
    }

    try:
        response = client.embed(texts=texts, **kwargs)
    except TypeError:
        inputs = [{"content": [{"type": "text", "text": text}]} for text in texts]
        response = client.embed(inputs=inputs, **kwargs)

    embeddings = extract_embeddings_from_response(response, config.embedding_type)
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != len(texts):
        raise ValueError(
            f"Expected embedding matrix with {len(texts)} rows, got shape {matrix.shape}."
        )
    return matrix


def manifest_path(output_dir):
    return Path(output_dir) / "manifest.json"


def part_npz_path(output_dir, part_index):
    return Path(output_dir) / "parts" / f"part-{part_index:05d}.npz"


def part_metadata_path(output_dir, part_index):
    return Path(output_dir) / "metadata" / f"part-{part_index:05d}.parquet"


def request_log_path(output_dir):
    return Path(output_dir) / "logs" / "request_log.jsonl"


def final_embedding_matrix_path(output_dir):
    return Path(output_dir) / "song_embeddings_float32.npy"


def final_index_path(output_dir):
    return Path(output_dir) / "song_embedding_index.parquet"


def ensure_embedding_output_dirs(output_dir):
    output = Path(output_dir)
    for subdir in ["parts", "metadata", "logs"]:
        (output / subdir).mkdir(parents=True, exist_ok=True)


def load_manifest(output_dir):
    path = manifest_path(output_dir)
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_manifest(output_dir, manifest):
    path = manifest_path(output_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    manifest = dict(manifest)
    manifest["updated_at"] = utc_now_iso()
    with path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    return path


def build_manifest(
    *,
    corpus_path,
    corpus_rows,
    corpus_sha256,
    embedding_config,
    text_config,
    batch_size,
    inputs_per_minute,
    tokens_per_minute,
    chars_per_token,
    checkpoint_batches,
):
    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": utc_now_iso(),
        "updated_at": utc_now_iso(),
        "corpus_path": str(corpus_path),
        "corpus_rows": int(corpus_rows),
        "corpus_fingerprint": corpus_sha256,
        "embedding_config": asdict(embedding_config),
        "text_config": asdict(text_config),
        "batch_size": int(batch_size),
        "inputs_per_minute": int(inputs_per_minute),
        "tokens_per_minute": int(tokens_per_minute),
        "chars_per_token": float(chars_per_token),
        "checkpoint_batches": int(checkpoint_batches),
        "parts": [],
        "embedded_rows": 0,
        "finalized": False,
    }


def assert_manifest_compatible(
    existing,
    desired,
):
    keys = [
        "schema_version",
        "corpus_fingerprint",
        "embedding_config",
        "text_config",
    ]
    mismatches = [key for key in keys if existing.get(key) != desired.get(key)]
    if mismatches:
        raise ValueError(
            "Existing embedding output directory was created with different settings: "
            + ", ".join(mismatches)
            + ". Use another --output-dir or rerun with the same configuration."
        )


def complete_part_indices(output_dir):
    output = Path(output_dir)
    part_dir = output / "parts"
    metadata_dir = output / "metadata"
    if not part_dir.exists() or not metadata_dir.exists():
        return []

    indices = []
    for npz_path in sorted(part_dir.glob("part-*.npz")):
        try:
            part_index = int(npz_path.stem.split("-")[-1])
        except ValueError:
            continue
        if (metadata_dir / f"part-{part_index:05d}.parquet").exists():
            indices.append(part_index)
    return indices


def next_part_index(output_dir):
    indices = complete_part_indices(output_dir)
    return (max(indices) + 1) if indices else 0


def read_complete_part_metadata(output_dir):
    frames = []
    for part_index in complete_part_indices(output_dir):
        frames.append(_read_parquet_frame(part_metadata_path(output_dir, part_index)))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def existing_doc_ids(output_dir):
    metadata = read_complete_part_metadata(output_dir)
    if metadata.empty or "doc_id" not in metadata:
        return set()
    return set(metadata["doc_id"].astype(str))


def write_embedding_part(
    output_dir,
    part_index,
    metadata,
    embeddings,
):
    output = Path(output_dir)
    ensure_embedding_output_dirs(output)
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError(f"Embedding part must be 2D, got shape {matrix.shape}.")
    if len(metadata) != matrix.shape[0]:
        raise ValueError(
            f"Metadata rows ({len(metadata)}) do not match embedding rows ({matrix.shape[0]})."
        )

    part_npz = part_npz_path(output, part_index)
    part_meta = part_metadata_path(output, part_index)
    part_metadata = metadata.reset_index(drop=True).copy()
    part_metadata["embedding_part"] = part_index
    part_metadata["embedding_row"] = range(matrix.shape[0])

    np.savez_compressed(part_npz, embeddings=matrix)
    _write_parquet_frame(part_metadata, part_meta)

    return {
        "part_index": int(part_index),
        "status": COMPLETE_PART_STATUS,
        "rows": int(matrix.shape[0]),
        "dimension": int(matrix.shape[1]),
        "metadata_path": str(part_meta),
        "embeddings_path": str(part_npz),
        "created_at": utc_now_iso(),
    }


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True))
        f.write("\n")


def assembly_output_paths(output_dir):
    return {
        "matrix": final_embedding_matrix_path(output_dir),
        "index": final_index_path(output_dir),
    }


def assemble_embedding_parts(output_dir):
    """Concatenate complete part files into one .npy matrix and one index table."""
    output = Path(output_dir)
    part_indices = complete_part_indices(output)
    if not part_indices:
        raise ValueError(f"No complete embedding parts found under {output}.")

    metadata_frames = []
    total_rows = 0
    dimension = None
    for part_index in part_indices:
        meta = _read_parquet_frame(part_metadata_path(output, part_index))
        with np.load(part_npz_path(output, part_index)) as data:
            matrix = data["embeddings"]
            if dimension is None:
                dimension = int(matrix.shape[1])
            elif int(matrix.shape[1]) != dimension:
                raise ValueError(
                    f"Part {part_index} has dimension {matrix.shape[1]}, expected {dimension}."
                )
            if len(meta) != matrix.shape[0]:
                raise ValueError(
                    f"Part {part_index} metadata rows do not match embedding rows."
                )
            total_rows += int(matrix.shape[0])
        metadata_frames.append(meta)

    assert dimension is not None
    matrix_path = final_embedding_matrix_path(output)
    index_path = final_index_path(output)
    matrix_path.parent.mkdir(parents=True, exist_ok=True)
    final_matrix = np.lib.format.open_memmap(
        matrix_path,
        mode="w+",
        dtype=np.float32,
        shape=(total_rows, dimension),
    )

    offset = 0
    for part_index in part_indices:
        with np.load(part_npz_path(output, part_index)) as data:
            matrix = np.asarray(data["embeddings"], dtype=np.float32)
        final_matrix[offset : offset + matrix.shape[0]] = matrix
        offset += matrix.shape[0]
    final_matrix.flush()

    index = pd.concat(metadata_frames, ignore_index=True)
    index["embedding_global_row"] = range(len(index))
    _write_parquet_frame(index, index_path)

    return {
        "matrix_path": str(matrix_path),
        "index_path": str(index_path),
        "rows": int(total_rows),
        "dimension": int(dimension),
        "part_count": len(part_indices),
        "assembled_at": utc_now_iso(),
    }


def public_metadata_columns(inputs):
    """Remove full embedding text before writing per-part metadata."""
    columns = [
        column
        for column in [
            "doc_id",
            "title",
            "artist",
            "source",
            "lyrics_char_len",
            "embedding_text_char_len",
        ]
        if column in inputs.columns
    ]
    return inputs[columns].copy()


def iter_unembedded_batches(
    inputs,
    already_done,
    batch_size,
):
    done = set(map(str, already_done))
    pending = inputs.loc[~inputs["doc_id"].astype(str).isin(done)].reset_index(
        drop=True
    )
    for start in range(0, len(pending), batch_size):
        yield pending.iloc[start : start + batch_size].copy()


def _write_parquet_frame(df, path):
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "Writing embedding parquet metadata requires pyarrow."
        ) from exc

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, path)


def _read_parquet_frame(path):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError(
            "Reading embedding parquet metadata requires pyarrow."
        ) from exc

    return pq.read_table(path).to_pandas()
