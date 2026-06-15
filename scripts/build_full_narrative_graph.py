#!/usr/bin/env python3
"""Build a resumable Stanford OpenIE graph for the complete StanLyric corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

from src.data import load_corpus
from src.openie_graph import (
    RAW_TRIPLE_COLUMNS,
    LyricSentenceConfig,
    OpenIERunConfig,
    TripleFilterConfig,
    compile_openie_bridge,
    export_narrative_graph_database,
    filter_and_collapse_triples,
    ingest_narrative_graph_batch,
    initialize_narrative_graph_database,
    narrative_graph_database_counts,
    prepare_lyric_sentences,
    read_openie_output,
    run_stanford_openie,
    write_openie_input,
)


PIPELINE_VERSION = 3
LOGGER = logging.getLogger("stanlyric.openie")


def default_java_executable(name: str) -> str:
    candidate = Path(sys.prefix) / "lib" / "jvm" / "bin" / name
    return str(candidate) if candidate.exists() else name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/processed/corpus.parquet")
    parser.add_argument("--corenlp-dir", default=".tools/stanford-corenlp-4.5.10")
    parser.add_argument("--output-dir", default="outputs/openie_graph_full")
    parser.add_argument(
        "--scratch-dir",
        help="Fast local directory for temporary Java input/output and compiled classes.",
    )
    parser.add_argument(
        "--assembly-work-dir",
        help="Fast local directory for temporary SQLite graph assembly.",
    )
    parser.add_argument("--batch-songs", type=int, default=500)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-songs", type=int)
    parser.add_argument("--min-confidence", type=float, default=0.55)
    parser.add_argument("--drop-questions", action="store_true")
    parser.add_argument("--java-memory", default="2g")
    parser.add_argument("--batch-timeout", type=int, default=7200)
    parser.add_argument("--java-bin", default=default_java_executable("java"))
    parser.add_argument("--javac-bin", default=default_java_executable("javac"))
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="Create resumable triple partitions but defer graph database assembly.",
    )
    parser.add_argument(
        "--assemble-only",
        action="store_true",
        help="Skip Stanford OpenIE and assemble the graph from completed partitions.",
    )
    parser.add_argument(
        "--log-file",
        help="Optional run log path; defaults to OUTPUT_DIR/logs/run-TIMESTAMP.log.",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    return parser.parse_args()


def corpus_fingerprint(corpus: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    for row in corpus[["doc_id", "title", "artist"]].itertuples(index=False):
        digest.update("\x1f".join(map(str, row)).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def write_json_atomic(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def write_parquet_atomic(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(path)


def validate_or_create_manifest(
    path: Path,
    corpus: pd.DataFrame,
    args: argparse.Namespace,
    sentence_config: LyricSentenceConfig,
    filter_config: TripleFilterConfig,
) -> dict:
    manifest = {
        "pipeline_version": PIPELINE_VERSION,
        "corpus_fingerprint": corpus_fingerprint(corpus),
        "songs": int(len(corpus)),
        "batch_songs": int(args.batch_songs),
        "sentence_config": asdict(sentence_config),
        "filter_config": asdict(filter_config),
        "corenlp_version": Path(args.corenlp_dir).name,
    }
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != manifest:
            raise ValueError(
                "The existing output manifest does not match this run. "
                "Use a new --output-dir for different corpus or configuration settings."
            )
        return existing
    write_json_atomic(manifest, path)
    return manifest


def batch_paths(
    output_dir: Path,
    batch_index: int,
    scratch_dir: Path | None = None,
) -> dict[str, Path]:
    name = f"part-{batch_index:05d}"
    work_dir = scratch_dir or output_dir / "work"
    return {
        "sentences": output_dir / "lyric_sentences" / f"{name}.parquet",
        "raw": output_dir / "raw_triples" / f"{name}.parquet",
        "accepted": output_dir / "accepted_triples" / f"{name}.parquet",
        "report": output_dir / "batch_reports" / f"{name}.json",
        "errors": output_dir / "skipped_passages" / f"{name}.tsv",
        "java_log": output_dir / "logs/java" / f"{name}.log",
        "input": work_dir / f"{name}-input.tsv",
        "output": work_dir / f"{name}-output.tsv",
    }


def aggregate_batch_reports(report_dir: Path) -> dict[str, int | float]:
    reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(report_dir.glob("part-*.json"))
    ]
    additive = {
        key
        for report in reports
        for key in report
        if key not in {"batch_index", "elapsed_seconds", "acceptance_rate"}
    }
    combined: dict[str, int | float] = {
        key: int(sum(int(report.get(key, 0)) for report in reports))
        for key in sorted(additive)
    }
    raw = int(combined.get("raw_triples", 0))
    accepted = int(combined.get("accepted_extractions", 0))
    combined["acceptance_rate"] = accepted / raw if raw else 0.0
    combined["completed_batches"] = len(reports)
    combined["elapsed_seconds"] = float(
        sum(float(report.get("elapsed_seconds", 0.0)) for report in reports)
    )
    return combined


def extract_batches(
    corpus: pd.DataFrame,
    args: argparse.Namespace,
    output_dir: Path,
    sentence_config: LyricSentenceConfig,
    filter_config: TripleFilterConfig,
) -> None:
    scratch_dir = Path(args.scratch_dir) if args.scratch_dir else None
    build_dir = (scratch_dir / "java_build") if scratch_dir else output_dir / "java_build"
    compile_openie_bridge(
        corenlp_dir=args.corenlp_dir,
        java_source="java/StanLyricOpenIE.java",
        build_dir=build_dir,
        javac_bin=args.javac_bin,
    )
    total_batches = (len(corpus) + args.batch_songs - 1) // args.batch_songs
    pending = []
    completed = 0
    for batch_index, start in enumerate(range(0, len(corpus), args.batch_songs)):
        paths = batch_paths(output_dir, batch_index, scratch_dir)
        if _batch_is_complete(paths):
            report = json.loads(paths["report"].read_text(encoding="utf-8"))
            completed += 1
            LOGGER.info(
                f"[{batch_index + 1}/{total_batches}] Resume: "
                f"{report['songs']:,} songs, {report['collapsed_triples']:,} triples"
            )
        else:
            pending.append((batch_index, start))

    progress = tqdm(
        total=total_batches,
        initial=completed,
        desc="Stanford OpenIE batches",
        unit="batch",
        dynamic_ncols=True,
        disable=args.no_progress,
    )
    try:
        if args.workers == 1:
            for batch_index, start in pending:
                report = _extract_one_batch(
                    corpus,
                    args,
                    output_dir,
                    sentence_config,
                    filter_config,
                    batch_index,
                    start,
                    total_batches,
                    build_dir,
                )
                _update_extraction_progress(progress, report)
            return

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(
                    _extract_one_batch,
                    corpus,
                    args,
                    output_dir,
                    sentence_config,
                    filter_config,
                    batch_index,
                    start,
                    total_batches,
                    build_dir,
                ): batch_index
                for batch_index, start in pending
            }
            for future in as_completed(futures):
                report = future.result()
                _update_extraction_progress(progress, report)
    finally:
        progress.close()


def _update_extraction_progress(progress: tqdm, report: dict) -> None:
    progress.update(1)
    progress.set_postfix(
        songs=f"{int(report['songs']):,}",
        passages=f"{int(report['sentences']):,}",
        triples=f"{int(report['collapsed_triples']):,}",
        skipped=int(report.get("skipped_passages", 0)),
    )


def _batch_is_complete(paths: dict[str, Path]) -> bool:
    return all(
        paths[name].exists()
        for name in ("report", "accepted", "raw", "sentences")
    )


def _extract_one_batch(
    corpus: pd.DataFrame,
    args: argparse.Namespace,
    output_dir: Path,
    sentence_config: LyricSentenceConfig,
    filter_config: TripleFilterConfig,
    batch_index: int,
    start: int,
    total_batches: int,
    build_dir: Path,
) -> dict[str, int | float]:
    scratch_dir = Path(args.scratch_dir) if args.scratch_dir else None
    paths = batch_paths(output_dir, batch_index, scratch_dir)
    started = time.monotonic()
    songs = corpus.iloc[start : start + args.batch_songs].copy()
    sentences = prepare_lyric_sentences(songs, sentence_config)
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)
    write_parquet_atomic(sentences, paths["sentences"])
    LOGGER.info(
        f"[{batch_index + 1}/{total_batches}] Extracting "
        f"{len(songs):,} songs and {len(sentences):,} unique passages"
    )

    if sentences.empty:
        raw = pd.DataFrame(columns=RAW_TRIPLE_COLUMNS)
        accepted, report = filter_and_collapse_triples(raw, filter_config)
    else:
        write_openie_input(sentences, paths["input"])
        run_stanford_openie(
            input_path=paths["input"],
            output_path=paths["output"],
            corenlp_dir=args.corenlp_dir,
            build_dir=build_dir,
            java_bin=args.java_bin,
            config=OpenIERunConfig(
                java_memory=args.java_memory,
                timeout_seconds=args.batch_timeout,
            ),
            error_path=paths["errors"],
            log_path=paths["java_log"],
        )
        raw = read_openie_output(paths["output"], sentences)
        accepted, report = filter_and_collapse_triples(raw, filter_config)

    write_parquet_atomic(raw, paths["raw"])
    write_parquet_atomic(accepted, paths["accepted"])
    report.update(
        {
            "batch_index": batch_index,
            "songs": int(len(songs)),
            "sentences": int(len(sentences)),
            "represented_passages": int(sentences["repeat_count"].sum())
            if len(sentences)
            else 0,
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "skipped_passages": _count_error_rows(paths["errors"]),
        }
    )
    write_json_atomic(report, paths["report"])
    for temporary in (paths["input"], paths["output"]):
        temporary.unlink(missing_ok=True)
    LOGGER.info(
        f"[{batch_index + 1}/{total_batches}] Saved "
        f"{report['raw_triples']:,} raw and "
        f"{report['collapsed_triples']:,} collapsed triples "
        f"in {report['elapsed_seconds']:.1f}s"
    )
    return report


def _count_error_rows(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as handle:
        return max(sum(1 for _ in handle) - 1, 0)


def assemble_graph(
    corpus: pd.DataFrame,
    output_dir: Path,
    work_dir: str | Path | None = None,
    no_progress: bool = False,
) -> dict[str, int | float]:
    database_path = output_dir / "narrative_graph.sqlite"
    work_dir = Path(work_dir) if work_dir else output_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    temporary_database = work_dir / "narrative_graph.sqlite.tmp"
    use_local_assembly = work_dir.resolve() != output_dir.resolve()
    for suffix in ("", "-wal", "-shm"):
        Path(str(temporary_database) + suffix).unlink(missing_ok=True)
    connection = initialize_narrative_graph_database(temporary_database)
    try:
        accepted_paths = sorted((output_dir / "accepted_triples").glob("part-*.parquet"))
        batch_size = json.loads((output_dir / "manifest.json").read_text())["batch_songs"]
        expected_batches = (len(corpus) + int(batch_size) - 1) // int(batch_size)
        if len(accepted_paths) != expected_batches:
            raise RuntimeError(
                f"Expected {expected_batches} accepted-triple partitions; "
                f"found {len(accepted_paths)}."
            )
        progress = tqdm(
            total=len(accepted_paths),
            desc="Graph assembly",
            unit="batch",
            dynamic_ncols=True,
            disable=no_progress,
        )
        try:
            for batch_index, accepted_path in enumerate(accepted_paths):
                start = batch_index * int(batch_size)
                songs = corpus.iloc[start : start + int(batch_size)]
                triples = pd.read_parquet(accepted_path)
                ingest_narrative_graph_batch(connection, songs, triples)
                LOGGER.info(
                    f"[graph {batch_index + 1}/{len(accepted_paths)}] "
                    f"Ingested {len(songs):,} songs and {len(triples):,} relations"
                )
                progress.update(1)
                progress.set_postfix(relations=f"{len(triples):,}")
        finally:
            progress.close()
        connection.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        counts = narrative_graph_database_counts(connection)
        exported = export_narrative_graph_database(connection, work_dir)
    finally:
        connection.close()
    if not use_local_assembly:
        temporary_database.replace(database_path)
        final_exports = exported
    else:
        database_copy = database_path.with_suffix(".sqlite.tmp")
        shutil.copy2(temporary_database, database_copy)
        database_copy.replace(database_path)
        temporary_database.unlink(missing_ok=True)
        final_exports = {}
        for name, source_path in exported.items():
            destination = output_dir / source_path.name
            destination_copy = destination.with_suffix(destination.suffix + ".tmp")
            shutil.copy2(source_path, destination_copy)
            destination_copy.replace(destination)
            source_path.unlink(missing_ok=True)
            final_exports[name] = destination

    report = aggregate_batch_reports(output_dir / "batch_reports")
    report.update(counts)
    report["songs"] = int(len(corpus))
    report["database"] = str(database_path)
    report["nodes_parquet"] = str(final_exports["nodes"])
    report["edges_parquet"] = str(final_exports["edges"])
    write_json_atomic(report, output_dir / "openie_extraction_report.json")
    return report


def main() -> None:
    args = parse_args()
    if args.batch_songs <= 0:
        raise ValueError("--batch-songs must be positive.")
    if args.workers <= 0:
        raise ValueError("--workers must be positive.")
    if args.extract_only and args.assemble_only:
        raise ValueError("--extract-only and --assemble-only are mutually exclusive.")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.scratch_dir:
        Path(args.scratch_dir).mkdir(parents=True, exist_ok=True)
    if args.assembly_work_dir:
        Path(args.assembly_work_dir).mkdir(parents=True, exist_ok=True)
    configure_logging(output_dir, args.log_file)
    LOGGER.info(
        "Environment: python=%s platform=%s cpu_count=%s",
        platform.python_version(),
        platform.platform(),
        os.cpu_count(),
    )
    LOGGER.info(
        "Paths: corpus=%s output=%s scratch=%s assembly_work=%s",
        Path(args.corpus).resolve(),
        output_dir.resolve(),
        Path(args.scratch_dir).resolve() if args.scratch_dir else "(output dir)",
        Path(args.assembly_work_dir).resolve()
        if args.assembly_work_dir
        else "(output dir)",
    )
    corpus = load_corpus(args.corpus)
    if args.max_songs is not None:
        corpus = corpus.head(args.max_songs).copy()
    sentence_config = LyricSentenceConfig()
    filter_config = TripleFilterConfig(
        min_confidence=args.min_confidence,
        drop_questions=args.drop_questions,
    )
    validate_or_create_manifest(
        output_dir / "manifest.json",
        corpus,
        args,
        sentence_config,
        filter_config,
    )
    LOGGER.info(
        f"Corpus-scale OpenIE run: {len(corpus):,} songs in batches of "
        f"{args.batch_songs:,}; workers={args.workers}; java_heap={args.java_memory}"
    )
    if not args.assemble_only:
        extract_batches(corpus, args, output_dir, sentence_config, filter_config)
    if args.extract_only:
        LOGGER.info("Extraction complete; graph assembly deferred by --extract-only.")
        return

    LOGGER.info("Assembling disk-backed graph database")
    report = assemble_graph(
        corpus,
        output_dir,
        work_dir=args.assembly_work_dir,
        no_progress=args.no_progress,
    )
    LOGGER.info("Full graph report:\n%s", json.dumps(report, indent=2))


def configure_logging(output_dir: Path, requested_path: str | None) -> Path:
    log_path = (
        Path(requested_path)
        if requested_path
        else output_dir
        / "logs"
        / f"run-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.log"
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.setLevel(logging.INFO)
    LOGGER.handlers.clear()
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )
    formatter.converter = time.gmtime
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    LOGGER.addHandler(stream_handler)
    LOGGER.addHandler(file_handler)
    LOGGER.info("Run log: %s", log_path.resolve())
    return log_path


if __name__ == "__main__":
    try:
        main()
    except Exception:
        LOGGER.exception("Corpus-scale OpenIE run failed")
        raise
