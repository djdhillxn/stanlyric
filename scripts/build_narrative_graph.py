#!/usr/bin/env python3
"""Extract Stanford OpenIE triples and build a lyric narrative graph."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.data import load_corpus
from src.openie_graph import (
    LyricSentenceConfig,
    OpenIERunConfig,
    TripleFilterConfig,
    build_narrative_graph,
    compile_openie_bridge,
    filter_and_collapse_triples,
    prepare_lyric_sentences,
    read_openie_output,
    run_stanford_openie,
    save_narrative_graph_artifacts,
    select_songs,
    write_openie_input,
)


DEFAULT_SONGS = (
    ("Eminem", "Lose Yourself"),
    ("Sting", "Desert Rose"),
    ("Michael Jackson", "Smooth Criminal"),
)


def parse_song(value: str) -> tuple[str, str]:
    try:
        artist, title = value.split("|", 1)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Songs must use the form 'Artist|Title'."
        ) from error
    if not artist.strip() or not title.strip():
        raise argparse.ArgumentTypeError("Artist and title must both be non-empty.")
    return artist.strip(), title.strip()


def default_java_executable(name: str) -> str:
    candidate = Path(sys.prefix) / "lib" / "jvm" / "bin" / name
    return str(candidate) if candidate.exists() else name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default="data/processed/corpus.parquet")
    parser.add_argument("--corenlp-dir", default=".tools/stanford-corenlp-4.5.10")
    parser.add_argument("--output-dir", default="outputs/openie_graph")
    parser.add_argument(
        "--song",
        action="append",
        type=parse_song,
        help="Song identity as 'Artist|Title'; repeat for multiple songs.",
    )
    parser.add_argument(
        "--all-songs",
        action="store_true",
        help="Process the corpus instead of the three-song demonstration.",
    )
    parser.add_argument(
        "--max-songs",
        type=int,
        help="Optional limit after song selection; useful for staged corpus runs.",
    )
    parser.add_argument("--min-confidence", type=float, default=0.55)
    parser.add_argument("--drop-questions", action="store_true")
    parser.add_argument("--java-memory", default="2g")
    parser.add_argument("--java-bin", default=default_java_executable("java"))
    parser.add_argument("--javac-bin", default=default_java_executable("javac"))
    parser.add_argument(
        "--reuse-raw",
        action="store_true",
        help="Reuse openie_raw_output.tsv and skip Java extraction.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    corpus = load_corpus(args.corpus)

    if args.all_songs and args.song:
        raise ValueError("Use either --all-songs or --song, not both.")
    if args.all_songs:
        selected = corpus
    else:
        selected = select_songs(corpus, args.song or DEFAULT_SONGS)
    if args.max_songs is not None:
        selected = selected.head(args.max_songs)
    if selected.empty:
        raise ValueError("No songs were selected.")

    sentence_config = LyricSentenceConfig()
    filter_config = TripleFilterConfig(
        min_confidence=args.min_confidence,
        drop_questions=args.drop_questions,
    )
    print(
        f"Preparing lyric sentences for {len(selected):,} songs: "
        + ", ".join(f"{row.title} - {row.artist}" for row in selected.itertuples())
    )
    sentences = prepare_lyric_sentences(selected, sentence_config)
    input_path = write_openie_input(sentences, output_dir / "openie_input.tsv")
    raw_output_path = output_dir / "openie_raw_output.tsv"

    if not args.reuse_raw:
        compile_openie_bridge(
            corenlp_dir=args.corenlp_dir,
            java_source="java/StanLyricOpenIE.java",
            build_dir=output_dir / "java_build",
            javac_bin=args.javac_bin,
        )
        print(f"Running Stanford OpenIE over {len(sentences):,} unique lyric sentences")
        run_stanford_openie(
            input_path=input_path,
            output_path=raw_output_path,
            corenlp_dir=args.corenlp_dir,
            build_dir=output_dir / "java_build",
            java_bin=args.java_bin,
            config=OpenIERunConfig(java_memory=args.java_memory),
        )
    elif not raw_output_path.exists():
        raise FileNotFoundError(f"Cannot reuse missing output: {raw_output_path}")

    raw_triples = read_openie_output(raw_output_path, sentences)
    accepted_triples, report = filter_and_collapse_triples(
        raw_triples,
        filter_config,
    )
    graph, nodes, edges = build_narrative_graph(accepted_triples)
    paths = save_narrative_graph_artifacts(
        output_dir=output_dir,
        sentences=sentences,
        raw_triples=raw_triples,
        accepted_triples=accepted_triples,
        graph=graph,
        nodes=nodes,
        edges=edges,
        extraction_report=report,
        sentence_config=sentence_config,
        filter_config=filter_config,
    )

    print("\nExtraction report:")
    print(json.dumps(report, indent=2))
    print(
        f"\nGraph: {graph.number_of_nodes():,} nodes, "
        f"{graph.number_of_edges():,} edges"
    )
    if not accepted_triples.empty:
        columns = [
            "title",
            "subject",
            "relation",
            "object",
            "confidence_max",
            "evidence_occurrences",
        ]
        print("\nHighest-confidence accepted triples:")
        print(accepted_triples[columns].head(20).to_string(index=False))
    print("\nArtifacts:")
    for name, path in paths.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
