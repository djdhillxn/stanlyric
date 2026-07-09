"""Embed StanLyric songs with Cohere Embed v4.

The runner is resumable: completed part files are skipped on rerun, and each
checkpoint writes metadata, compressed embeddings, a manifest, and request logs.
"""

from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from src.cohere_embeddings import (
    CohereEmbeddingConfig,
    DEFAULT_BATCH_SIZE,
    DEFAULT_CHECKPOINT_BATCHES,
    DEFAULT_CHARS_PER_TOKEN,
    DEFAULT_EMBEDDING_TYPE,
    DEFAULT_INPUTS_PER_MINUTE,
    DEFAULT_INPUT_TYPE,
    DEFAULT_MODEL,
    DEFAULT_OUTPUT_DIMENSION,
    DEFAULT_TOKENS_PER_MINUTE,
    InputsPerMinuteLimiter,
    SongEmbeddingTextConfig,
    append_jsonl,
    assemble_embedding_parts,
    assert_manifest_compatible,
    build_embedding_inputs,
    build_manifest,
    corpus_fingerprint,
    create_cohere_client,
    ensure_embedding_output_dirs,
    estimate_api_calls,
    estimate_batch_tokens,
    estimate_embedding_bytes,
    estimate_minimum_minutes,
    existing_doc_ids,
    final_embedding_matrix_path,
    final_index_path,
    human_bytes,
    iter_unembedded_batches,
    load_manifest,
    next_part_index,
    public_metadata_columns,
    request_log_path,
    utc_now_iso,
    write_embedding_part,
    write_manifest,
)
from src.data import load_corpus


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build resumable Cohere Embed v4 song embeddings."
    )
    parser.add_argument("--corpus", default="data/processed/corpus.parquet")
    parser.add_argument("--output-dir", default="data/processed/cohere_embeddings")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--input-type", default=DEFAULT_INPUT_TYPE)
    parser.add_argument("--embedding-type", default=DEFAULT_EMBEDDING_TYPE)
    parser.add_argument("--output-dimension", type=int, default=DEFAULT_OUTPUT_DIMENSION)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--inputs-per-minute", type=int, default=DEFAULT_INPUTS_PER_MINUTE)
    parser.add_argument(
        "--tokens-per-minute",
        type=int,
        default=DEFAULT_TOKENS_PER_MINUTE,
        help=(
            "Approximate text-token budget per minute. Use 80000-90000 for Cohere "
            "trial keys with a 100000 token/minute limit. Set 0 to disable."
        ),
    )
    parser.add_argument(
        "--chars-per-token",
        type=float,
        default=DEFAULT_CHARS_PER_TOKEN,
        help="Approximate tokenizer ratio used by --tokens-per-minute.",
    )
    parser.add_argument(
        "--checkpoint-batches",
        type=int,
        default=DEFAULT_CHECKPOINT_BATCHES,
        help="Save one part after this many API batches.",
    )
    parser.add_argument("--max-chars", type=int, default=6000)
    parser.add_argument("--max-docs", type=int, default=None)
    parser.add_argument("--api-key-env", default="COHERE_API_KEY")
    parser.add_argument("--max-retries", type=int, default=6)
    parser.add_argument("--retry-base-seconds", type=float, default=2.0)
    parser.add_argument("--retry-max-seconds", type=float, default=90.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--assemble-only", action="store_true")
    parser.add_argument("--no-assemble", action="store_true")
    parser.add_argument("--no-title-artist", action="store_true")
    return parser.parse_args()


def exception_status_code(exc: Exception) -> int | None:
    for attr in ["status_code", "status"]:
        value = getattr(exc, attr, None)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                pass
    response = getattr(exc, "response", None)
    if response is not None:
        value = getattr(response, "status_code", None)
        if value is not None:
            try:
                return int(value)
            except (TypeError, ValueError):
                pass
    return None


def retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    value = headers.get("retry-after") or headers.get("Retry-After")
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def is_retryable(exc: Exception) -> bool:
    status = exception_status_code(exc)
    if status is None:
        name = type(exc).__name__.lower()
        return any(token in name for token in ["timeout", "connection", "rate"])
    return status == 429 or 500 <= status < 600


def embed_with_retries(
    *,
    client: Any,
    texts: list[str],
    embedding_config: CohereEmbeddingConfig,
    max_retries: int,
    retry_base_seconds: float,
    retry_max_seconds: float,
    output_dir: Path,
    batch_doc_ids: list[str],
) -> np.ndarray:
    from src.cohere_embeddings import embed_texts

    attempt = 0
    while True:
        try:
            return embed_texts(client, texts, embedding_config)
        except Exception as exc:
            attempt += 1
            status = exception_status_code(exc)
            if attempt > max_retries or not is_retryable(exc):
                append_jsonl(
                    request_log_path(output_dir),
                    {
                        "event": "request_failed",
                        "time": utc_now_iso(),
                        "attempt": attempt,
                        "status_code": status,
                        "doc_ids": batch_doc_ids,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                )
                raise

            retry_after = retry_after_seconds(exc)
            if retry_after is None:
                backoff = min(
                    retry_max_seconds,
                    retry_base_seconds * (2 ** (attempt - 1)),
                )
                retry_after = backoff + random.uniform(0.0, min(1.0, backoff * 0.1))

            append_jsonl(
                request_log_path(output_dir),
                {
                    "event": "request_retry",
                    "time": utc_now_iso(),
                    "attempt": attempt,
                    "status_code": status,
                    "sleep_seconds": round(float(retry_after), 3),
                    "doc_ids": batch_doc_ids,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
            )
            time.sleep(float(retry_after))


def print_run_estimate(
    *,
    corpus_path: Path,
    output_dir: Path,
    n_rows: int,
    embedding_config: CohereEmbeddingConfig,
    batch_size: int,
    inputs_per_minute: int,
    tokens_per_minute: int,
) -> None:
    api_calls = estimate_api_calls(n_rows, batch_size)
    storage = estimate_embedding_bytes(n_rows, embedding_config.output_dimension)
    minimum_minutes = estimate_minimum_minutes(n_rows, inputs_per_minute)
    print(f"Corpus: {corpus_path}")
    print(f"Output: {output_dir}")
    print(f"Rows to embed: {n_rows:,}")
    print(f"Model: {embedding_config.model}")
    print(f"Input type: {embedding_config.input_type}")
    print(f"Embedding type: {embedding_config.embedding_type}")
    print(f"Output dimension: {embedding_config.output_dimension:,}")
    print(f"Batch size: {batch_size:,}")
    print(f"Estimated API calls: {api_calls:,}")
    print(f"Estimated final matrix size: {human_bytes(storage)}")
    if minimum_minutes is not None:
        print(
            "Theoretical lower bound at "
            f"{inputs_per_minute:,} inputs/minute: {minimum_minutes:.1f} minutes"
        )
    else:
        print("Rate limiter disabled by --inputs-per-minute 0.")
    if tokens_per_minute > 0:
        print(f"Approximate token limiter: {tokens_per_minute:,} tokens/minute")
    else:
        print("Approximate token limiter disabled by --tokens-per-minute 0.")


def flush_part(
    *,
    output_dir: Path,
    part_index: int,
    metadata_frames: list[pd.DataFrame],
    embedding_matrices: list[np.ndarray],
    manifest: dict[str, Any],
) -> int:
    if not metadata_frames:
        return part_index
    metadata = pd.concat(metadata_frames, ignore_index=True)
    embeddings = np.vstack(embedding_matrices).astype(np.float32, copy=False)
    part_record = write_embedding_part(output_dir, part_index, metadata, embeddings)

    existing_parts = {
        int(part["part_index"]): part
        for part in manifest.get("parts", [])
        if "part_index" in part
    }
    existing_parts[part_index] = part_record
    manifest["parts"] = [existing_parts[key] for key in sorted(existing_parts)]
    manifest["embedded_rows"] = int(sum(part["rows"] for part in manifest["parts"]))
    manifest["finalized"] = False
    write_manifest(output_dir, manifest)
    print(
        f"Saved part {part_index:05d}: {len(metadata):,} rows, "
        f"{human_bytes(embeddings.nbytes)}"
    )
    return part_index + 1


def main() -> None:
    args = parse_args()
    corpus_path = Path(args.corpus)
    output_dir = Path(args.output_dir)

    if args.batch_size <= 0 or args.batch_size > 96:
        raise ValueError("Cohere Embed supports at most 96 texts per request; set 1 <= batch-size <= 96.")
    if args.checkpoint_batches <= 0:
        raise ValueError("--checkpoint-batches must be positive.")

    embedding_config = CohereEmbeddingConfig(
        model=args.model,
        input_type=args.input_type,
        embedding_type=args.embedding_type,
        output_dimension=args.output_dimension,
    )
    text_config = SongEmbeddingTextConfig(
        include_title_artist=not args.no_title_artist,
        max_chars=args.max_chars,
    )

    if args.assemble_only:
        result = assemble_embedding_parts(output_dir)
        manifest = load_manifest(output_dir) or {}
        manifest["finalized"] = True
        manifest["final_artifacts"] = result
        write_manifest(output_dir, manifest)
        print(f"Assembled {result['rows']:,} rows x {result['dimension']:,} dimensions.")
        print(f"Matrix: {result['matrix_path']}")
        print(f"Index: {result['index_path']}")
        return

    corpus = load_corpus(corpus_path)
    if args.max_docs is not None:
        corpus = corpus.head(args.max_docs).copy()
    inputs = build_embedding_inputs(corpus, text_config)
    fingerprint = corpus_fingerprint(corpus)
    desired_manifest = build_manifest(
        corpus_path=corpus_path,
        corpus_rows=len(corpus),
        corpus_sha256=fingerprint,
        embedding_config=embedding_config,
        text_config=text_config,
        batch_size=args.batch_size,
        inputs_per_minute=args.inputs_per_minute,
        tokens_per_minute=args.tokens_per_minute,
        chars_per_token=args.chars_per_token,
        checkpoint_batches=args.checkpoint_batches,
    )

    print_run_estimate(
        corpus_path=corpus_path,
        output_dir=output_dir,
        n_rows=len(inputs),
        embedding_config=embedding_config,
        batch_size=args.batch_size,
        inputs_per_minute=args.inputs_per_minute,
        tokens_per_minute=args.tokens_per_minute,
    )
    if args.dry_run:
        return

    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise EnvironmentError(
            f"Missing Cohere API key. Set {args.api_key_env}, for example:\n"
            f"  export {args.api_key_env}='your_key_here'"
        )

    ensure_embedding_output_dirs(output_dir)
    existing_manifest = load_manifest(output_dir)
    if existing_manifest:
        assert_manifest_compatible(existing_manifest, desired_manifest)
        manifest = existing_manifest
    else:
        manifest = desired_manifest
        write_manifest(output_dir, manifest)
    manifest["last_run_settings"] = {
        "batch_size": int(args.batch_size),
        "inputs_per_minute": int(args.inputs_per_minute),
        "tokens_per_minute": int(args.tokens_per_minute),
        "chars_per_token": float(args.chars_per_token),
        "checkpoint_batches": int(args.checkpoint_batches),
        "max_retries": int(args.max_retries),
        "retry_max_seconds": float(args.retry_max_seconds),
        "started_at": utc_now_iso(),
    }

    completed_doc_ids = existing_doc_ids(output_dir)
    pending_rows = len(inputs) - len(completed_doc_ids)
    if pending_rows <= 0:
        print("All corpus rows already have complete embedding parts.")
    else:
        print(f"Completed rows found: {len(completed_doc_ids):,}")
        print(f"Pending rows: {pending_rows:,}")

        client = create_cohere_client(api_key)
        input_limiter = InputsPerMinuteLimiter(args.inputs_per_minute)
        token_limiter = InputsPerMinuteLimiter(args.tokens_per_minute)
        part_index = next_part_index(output_dir)
        metadata_frames: list[pd.DataFrame] = []
        embedding_matrices: list[np.ndarray] = []
        batches_since_flush = 0

        progress = tqdm(
            total=len(inputs),
            initial=len(completed_doc_ids),
            unit="song",
            desc="Cohere embeddings",
        )
        try:
            for batch in iter_unembedded_batches(inputs, completed_doc_ids, args.batch_size):
                texts = batch["embedding_text"].astype(str).tolist()
                doc_ids = batch["doc_id"].astype(str).tolist()
                estimated_tokens = estimate_batch_tokens(texts, args.chars_per_token)
                slept_inputs = input_limiter.wait(len(texts))
                slept_tokens = token_limiter.wait(estimated_tokens)
                started = time.perf_counter()
                embeddings = embed_with_retries(
                    client=client,
                    texts=texts,
                    embedding_config=embedding_config,
                    max_retries=args.max_retries,
                    retry_base_seconds=args.retry_base_seconds,
                    retry_max_seconds=args.retry_max_seconds,
                    output_dir=output_dir,
                    batch_doc_ids=doc_ids,
                )
                elapsed = time.perf_counter() - started
                append_jsonl(
                    request_log_path(output_dir),
                    {
                        "event": "request_complete",
                        "time": utc_now_iso(),
                        "rows": len(texts),
                        "estimated_tokens": int(estimated_tokens),
                        "seconds": round(float(elapsed), 3),
                        "input_limiter_sleep_seconds": round(float(slept_inputs), 3),
                        "token_limiter_sleep_seconds": round(float(slept_tokens), 3),
                        "first_doc_id": doc_ids[0],
                        "last_doc_id": doc_ids[-1],
                    },
                )

                metadata_frames.append(public_metadata_columns(batch))
                embedding_matrices.append(embeddings)
                completed_doc_ids.update(doc_ids)
                batches_since_flush += 1
                progress.update(len(texts))

                if batches_since_flush >= args.checkpoint_batches:
                    part_index = flush_part(
                        output_dir=output_dir,
                        part_index=part_index,
                        metadata_frames=metadata_frames,
                        embedding_matrices=embedding_matrices,
                        manifest=manifest,
                    )
                    metadata_frames.clear()
                    embedding_matrices.clear()
                    batches_since_flush = 0
        except KeyboardInterrupt:
            if metadata_frames:
                flush_part(
                    output_dir=output_dir,
                    part_index=part_index,
                    metadata_frames=metadata_frames,
                    embedding_matrices=embedding_matrices,
                    manifest=manifest,
                )
            raise
        except Exception:
            if metadata_frames:
                flush_part(
                    output_dir=output_dir,
                    part_index=part_index,
                    metadata_frames=metadata_frames,
                    embedding_matrices=embedding_matrices,
                    manifest=manifest,
                )
            raise
        finally:
            progress.close()

        if metadata_frames:
            flush_part(
                output_dir=output_dir,
                part_index=part_index,
                metadata_frames=metadata_frames,
                embedding_matrices=embedding_matrices,
                manifest=manifest,
            )

    if not args.no_assemble:
        result = assemble_embedding_parts(output_dir)
        manifest = load_manifest(output_dir) or manifest
        manifest["finalized"] = True
        manifest["final_artifacts"] = result
        write_manifest(output_dir, manifest)
        print(f"Assembled {result['rows']:,} rows x {result['dimension']:,} dimensions.")
        print(f"Matrix: {final_embedding_matrix_path(output_dir)}")
        print(f"Index: {final_index_path(output_dir)}")


if __name__ == "__main__":
    main()
