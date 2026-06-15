#!/usr/bin/env python3
"""Estimate a StanLyric browser-index size from a corpus sample.

The estimator reads Parquet in batches, applies the same tokenizer used by the
web exporter, and models the JSON sections that grow with document count. It
does not build an index or write a corpus artifact.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterator

import pyarrow.parquet as pq

from export_stanlyric_web import (
    ARTIST_COLUMNS,
    LYRIC_COLUMNS,
    SOURCE_COLUMNS,
    TITLE_COLUMNS,
    canonical,
    tokenize,
)

UNKNOWN_ARTISTS = {"unknown", "unknown artist", "unknown artists", "n/a", "na", "none", "null"}


def infer_name(names: list[str], candidates: list[str]) -> str | None:
    lookup = {canonical(name): name for name in names}
    for candidate in candidates:
        if candidate in lookup:
            return lookup[candidate]
    for candidate in candidates:
        for normalized, original in lookup.items():
            if candidate in normalized:
                return original
    return None


def iter_parquet_rows(path: Path, columns: list[str], batch_size: int) -> Iterator[dict[str, Any]]:
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=batch_size, columns=columns):
        yield from batch.to_pylist()


def average_integer_digits(limit: int) -> float:
    if limit <= 0:
        return 1.0
    total = 0
    start = 0
    digits = 1
    while start < limit:
        end = min(limit, 10**digits)
        total += (end - start) * digits
        start = end
        digits += 1
    return total / limit


def fit_vocabulary_size(points: list[tuple[int, int]], target_docs: int) -> tuple[int, float]:
    usable = points[-4:] if len(points) >= 4 else points
    xs = [math.log(docs) for docs, _ in usable]
    ys = [math.log(vocab) for _, vocab in usable]
    x_mean = sum(xs) / len(xs)
    y_mean = sum(ys) / len(ys)
    denominator = sum((value - x_mean) ** 2 for value in xs)
    beta = (
        sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys)) / denominator
        if denominator
        else 0.0
    )
    intercept = y_mean - beta * x_mean
    estimate = round(math.exp(intercept + beta * math.log(target_docs)))
    return max(estimate, usable[-1][1]), beta


def format_bytes(value: float) -> str:
    units = ["B", "KiB", "MiB", "GiB", "TiB"]
    size = float(value)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} TiB"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="A representative Parquet shard.")
    parser.add_argument("--sample-docs", type=int, default=100_000)
    parser.add_argument("--target-docs", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=10_000)
    parser.add_argument(
        "--gzip-ratio",
        type=float,
        default=0.30,
        help="Expected gzip bytes divided by raw JSON bytes.",
    )
    parser.add_argument(
        "--exclude-unknown-artists",
        action="store_true",
        help="Skip blank artists and common unknown-artist markers.",
    )
    args = parser.parse_args()

    parquet = pq.ParquetFile(args.input)
    names = parquet.schema_arrow.names
    lyric_col = infer_name(names, LYRIC_COLUMNS)
    title_col = infer_name(names, TITLE_COLUMNS)
    artist_col = infer_name(names, ARTIST_COLUMNS)
    source_col = infer_name(names, SOURCE_COLUMNS)
    if lyric_col is None:
        raise ValueError(f"Could not infer a lyrics column from {names}")

    columns = [name for name in [lyric_col, title_col, artist_col, source_col] if name]
    vocabulary: set[str] = set()
    vocabulary_points: list[tuple[int, int]] = []
    total_tokens = 0
    total_postings = 0
    total_tf_digits = 0
    total_lyric_chars = 0
    total_escaped_lyric_bytes = 0
    total_doc_json_bytes = 0
    total_doc_len_digits = 0
    checkpoints = {
        min(args.sample_docs, value)
        for value in [1_000, 5_000, 10_000, 25_000, 50_000, 100_000, args.sample_docs]
    }

    sampled = 0
    scanned = 0
    excluded_unknown_artists = 0
    for row in iter_parquet_rows(args.input, columns, args.batch_size):
        scanned += 1
        artist = str(row.get(artist_col) or "").strip() if artist_col else ""
        if args.exclude_unknown_artists and (
            not artist or artist.casefold() in UNKNOWN_ARTISTS
        ):
            excluded_unknown_artists += 1
            continue

        sampled += 1
        lyrics = str(row.get(lyric_col) or "")
        frequencies = Counter(tokenize(lyrics))
        vocabulary.update(frequencies)
        total_tokens += sum(frequencies.values())
        total_postings += len(frequencies)
        total_tf_digits += sum(len(str(value)) for value in frequencies.values())
        total_lyric_chars += len(lyrics)
        total_escaped_lyric_bytes += len(
            json.dumps(lyrics, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        )

        doc = {
            "doc_id": f"song_{sampled - 1:07d}",
            "title": str(row.get(title_col) or "") if title_col else "",
            "artist": artist,
            "source": str(row.get(source_col) or "") if source_col else "",
            "lyrics_char_len": len(lyrics),
        }
        total_doc_json_bytes += len(
            json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        )
        total_doc_len_digits += len(str(sum(frequencies.values())))

        if sampled in checkpoints:
            vocabulary_points.append((sampled, len(vocabulary)))
        if sampled >= args.sample_docs:
            break

    if sampled == 0:
        raise ValueError("No rows were read from the sample.")

    target_vocab, beta = fit_vocabulary_size(vocabulary_points, args.target_docs)
    postings_per_doc = total_postings / sampled
    target_postings = round(postings_per_doc * args.target_docs)
    average_tf_digits = total_tf_digits / total_postings
    average_doc_index_digits = average_integer_digits(args.target_docs)
    average_term_json_bytes = sum(
        len(json.dumps(term, ensure_ascii=False).encode("utf-8")) for term in vocabulary
    ) / len(vocabulary)

    docs_bytes = (total_doc_json_bytes / sampled + 1) * args.target_docs + 1
    doc_lens_bytes = (total_doc_len_digits / sampled + 1) * args.target_docs + 1
    posting_pair_bytes = average_doc_index_digits + average_tf_digits + 3
    postings_bytes = (
        target_postings * (posting_pair_bytes + 1)
        + target_vocab * (average_term_json_bytes + 3)
        + 1
    )
    idf_bytes = target_vocab * (average_term_json_bytes + 13) + 1
    fixed_bytes = 1_024
    raw_bytes = docs_bytes + doc_lens_bytes + postings_bytes + idf_bytes + fixed_bytes
    gzip_bytes = raw_bytes * args.gzip_ratio
    full_lyrics_bytes = raw_bytes + (total_escaped_lyric_bytes / sampled + 10) * args.target_docs

    result = {
        "sample": {
            "documents": sampled,
            "source_rows_scanned": scanned,
            "unknown_artist_rows_excluded": excluded_unknown_artists,
            "average_lyric_characters": total_lyric_chars / sampled,
            "average_tokens": total_tokens / sampled,
            "average_unique_terms": postings_per_doc,
            "observed_vocabulary": len(vocabulary),
            "vocabulary_curve": vocabulary_points,
        },
        "target": {
            "documents": args.target_docs,
            "projected_vocabulary": target_vocab,
            "heaps_beta": beta,
            "projected_posting_pairs": target_postings,
            "estimated_sections": {
                "docs_bytes": round(docs_bytes),
                "doc_lens_bytes": round(doc_lens_bytes),
                "idf_bytes": round(idf_bytes),
                "postings_bytes": round(postings_bytes),
            },
            "without_lyrics_raw_bytes": round(raw_bytes),
            "without_lyrics_raw": format_bytes(raw_bytes),
            "without_lyrics_gzip_bytes": round(gzip_bytes),
            "without_lyrics_gzip": format_bytes(gzip_bytes),
            "with_lyrics_raw_bytes": round(full_lyrics_bytes),
            "with_lyrics_raw": format_bytes(full_lyrics_bytes),
        },
        "assumptions": {
            "gzip_ratio": args.gzip_ratio,
            "sample_is_representative": True,
            "same_tokenizer_and_json_shape_as_export_stanlyric_web": True,
        },
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
