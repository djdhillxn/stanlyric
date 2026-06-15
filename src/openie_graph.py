"""Stanford OpenIE extraction and lyric narrative graph construction."""

from __future__ import annotations

import json
import hashlib
import os
import re
import sqlite3
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import networkx as nx
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.data import normalize_song_component


SECTION_HEADER_RE = re.compile(
    r"^\s*[\[(](?:verse|chorus|bridge|intro|outro|hook|pre-chorus|refrain|interlude)"
    r"[^\])]*[\])]\s*$",
    re.IGNORECASE,
)
TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9']*")
VOCALIZATION_RE = re.compile(
    r"^(?:(?:oh+|ooh+|ah+|uh+|mm+|la+|na+|yeah+|yo+|whoa+|woah+|"
    r"doo+|ba+|da+|cha+|shoo+)[!,.? -]*){1,8}$",
    re.IGNORECASE,
)
QUESTION_RE = re.compile(r"\?\s*$")
NEGATION_RE = re.compile(
    r"\b(?:no|not|never|neither|nor|nobody|nothing|nowhere|"
    r"can't|cannot|don't|doesn't|didn't|won't|wouldn't|isn't|aren't|wasn't|weren't)\b",
    re.IGNORECASE,
)
PLACEHOLDER_RE = re.compile(r"(?:\*{2,}|\?{3,}|_{3,}|\ufffd)")
DETERMINERS = {"a", "an", "the"}
FIRST_PERSON = {"i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves"}
SECOND_PERSON = {"you", "your", "yours", "yourself", "yourselves"}
THIRD_PERSON = {
    "he",
    "him",
    "his",
    "himself",
    "she",
    "her",
    "hers",
    "herself",
    "it",
    "its",
    "itself",
    "they",
    "them",
    "their",
    "theirs",
    "themselves",
}
SENTENCE_COLUMNS = [
    "sentence_id",
    "doc_id",
    "title",
    "artist",
    "sentence_text",
    "stanza_index",
    "line_start",
    "line_end",
    "repeat_count",
]
RAW_TRIPLE_COLUMNS = [
    "sentence_id",
    "confidence",
    "subject",
    "relation",
    "object",
    "subject_lemma",
    "relation_lemma",
    "object_lemma",
]
ACCEPTED_TRIPLE_COLUMNS = [
    "triple_id",
    "doc_id",
    "title",
    "artist",
    "subject",
    "relation",
    "object",
    "subject_key",
    "relation_key",
    "object_key",
    "confidence_max",
    "confidence_mean",
    "extraction_count",
    "evidence_occurrences",
    "negated",
    "is_question",
    "subject_is_pronoun",
    "object_is_pronoun",
    "evidence_sentences",
    "sentence_ids",
]


@dataclass(frozen=True)
class LyricSentenceConfig:
    min_tokens: int = 4
    max_lines: int = 3
    max_chars: int = 320
    drop_vocalizations: bool = True


@dataclass(frozen=True)
class TripleFilterConfig:
    min_confidence: float = 0.55
    max_subject_tokens: int = 12
    max_relation_tokens: int = 10
    max_object_tokens: int = 18
    drop_questions: bool = False
    drop_both_pronoun_arguments: bool = True


@dataclass(frozen=True)
class OpenIERunConfig:
    java_memory: str = "2g"
    timeout_seconds: int = 1800


def prepare_lyric_sentences(
    corpus: pd.DataFrame,
    config: LyricSentenceConfig | None = None,
) -> pd.DataFrame:
    """Turn lyric lines into unique, provenance-preserving pseudo-sentences."""
    config = config or LyricSentenceConfig()
    required = {"doc_id", "title", "artist", "lyrics"}
    missing = required - set(corpus.columns)
    if missing:
        raise ValueError(f"Corpus is missing columns: {sorted(missing)}")

    records = []
    for _, song in corpus.iterrows():
        candidates = _song_sentence_candidates(str(song["lyrics"]), config)
        grouped: dict[str, dict] = {}
        for candidate in candidates:
            key = _sentence_key(candidate["sentence_text"])
            if not key:
                continue
            if key not in grouped:
                grouped[key] = {**candidate, "repeat_count": 1}
            else:
                grouped[key]["repeat_count"] += 1

        for sentence_number, candidate in enumerate(grouped.values(), start=1):
            records.append(
                {
                    "sentence_id": f"{song['doc_id']}_s{sentence_number:04d}",
                    "doc_id": str(song["doc_id"]),
                    "title": str(song["title"]),
                    "artist": str(song["artist"]),
                    **candidate,
                }
            )
    return pd.DataFrame(records, columns=SENTENCE_COLUMNS)


def write_openie_input(sentences: pd.DataFrame, path: str | Path) -> Path:
    """Write sentence IDs and one-line text for the Java bridge."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in sentences.itertuples(index=False):
            text = re.sub(r"[\t\r\n]+", " ", str(row.sentence_text)).strip()
            handle.write(f"{row.sentence_id}\t{text}\n")
    return path


def compile_openie_bridge(
    *,
    corenlp_dir: str | Path,
    java_source: str | Path,
    build_dir: str | Path,
    javac_bin: str = "javac",
) -> Path:
    """Compile the small Java API bridge against a CoreNLP distribution."""
    corenlp_dir = Path(corenlp_dir).resolve()
    java_source = Path(java_source).resolve()
    build_dir = Path(build_dir).resolve()
    if not corenlp_dir.exists():
        raise FileNotFoundError(f"CoreNLP directory does not exist: {corenlp_dir}")
    if not java_source.exists():
        raise FileNotFoundError(f"Java bridge source does not exist: {java_source}")
    build_dir.mkdir(parents=True, exist_ok=True)
    command = [
        javac_bin,
        "-encoding",
        "UTF-8",
        "-cp",
        str(corenlp_dir / "*"),
        "-d",
        str(build_dir),
        str(java_source),
    ]
    subprocess.run(command, check=True, text=True, capture_output=True)
    class_file = build_dir / "StanLyricOpenIE.class"
    if not class_file.exists():
        raise RuntimeError("Java bridge compilation completed without a class file.")
    return class_file


def run_stanford_openie(
    *,
    input_path: str | Path,
    output_path: str | Path,
    corenlp_dir: str | Path,
    build_dir: str | Path,
    java_bin: str = "java",
    config: OpenIERunConfig | None = None,
    error_path: str | Path | None = None,
    log_path: str | Path | None = None,
) -> Path:
    """Run the compiled Stanford OpenIE bridge over prepared sentences."""
    config = config or OpenIERunConfig()
    input_path = Path(input_path).resolve()
    output_path = Path(output_path).resolve()
    corenlp_dir = Path(corenlp_dir).resolve()
    build_dir = Path(build_dir).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    classpath = os.pathsep.join([str(corenlp_dir / "*"), str(build_dir)])
    command = [
        java_bin,
        f"-Xmx{config.java_memory}",
        "-cp",
        classpath,
        "StanLyricOpenIE",
        str(input_path),
        str(output_path),
    ]
    if error_path is not None:
        error_path = Path(error_path).resolve()
        error_path.parent.mkdir(parents=True, exist_ok=True)
        command.append(str(error_path))
    if log_path is None:
        subprocess.run(
            command,
            check=True,
            text=True,
            timeout=config.timeout_seconds,
        )
    else:
        log_path = Path(log_path).resolve()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as log_handle:
            subprocess.run(
                command,
                check=True,
                text=True,
                timeout=config.timeout_seconds,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
            )
    return output_path


def read_openie_output(
    output_path: str | Path,
    sentences: pd.DataFrame,
) -> pd.DataFrame:
    """Attach song and sentence provenance to raw Stanford OpenIE triples."""
    output_path = Path(output_path)
    if not output_path.exists() or output_path.stat().st_size == 0:
        return pd.DataFrame(columns=RAW_TRIPLE_COLUMNS)
    triples = pd.read_csv(
        output_path,
        sep="\t",
        dtype=str,
        keep_default_na=False,
    )
    missing = set(RAW_TRIPLE_COLUMNS) - set(triples.columns)
    if missing:
        raise ValueError(f"OpenIE output is missing columns: {sorted(missing)}")
    provenance = sentences[
        [
            "sentence_id",
            "doc_id",
            "title",
            "artist",
            "sentence_text",
            "stanza_index",
            "line_start",
            "line_end",
            "repeat_count",
        ]
    ]
    triples = triples.merge(provenance, on="sentence_id", how="left", validate="many_to_one")
    triples["confidence"] = pd.to_numeric(triples["confidence"], errors="coerce")
    triples["is_question"] = triples["sentence_text"].fillna("").str.contains(QUESTION_RE)
    triples["negated"] = triples["sentence_text"].fillna("").str.contains(NEGATION_RE)
    return triples


def filter_and_collapse_triples(
    raw_triples: pd.DataFrame,
    config: TripleFilterConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, int | float]]:
    """Quality-filter OpenIE rows and collapse repeated chorus extractions."""
    config = config or TripleFilterConfig()
    if raw_triples.empty:
        return pd.DataFrame(columns=ACCEPTED_TRIPLE_COLUMNS), _empty_filter_report()

    working = raw_triples.copy()
    working["subject_text"] = (
        working["subject_lemma"].replace("", pd.NA).fillna(working["subject"]).astype(str)
    )
    working["relation_text"] = (
        working["relation_lemma"].replace("", pd.NA).fillna(working["relation"]).astype(str)
    )
    working["object_text"] = (
        working["object_lemma"].replace("", pd.NA).fillna(working["object"]).astype(str)
    )
    working["subject_is_pronoun"] = working["subject_text"].map(_is_pronoun_only)
    working["object_is_pronoun"] = working["object_text"].map(_is_pronoun_only)

    reasons = pd.Series("", index=working.index, dtype=object)
    reasons = reasons.mask(working["confidence"].isna(), "missing_confidence")
    reasons = reasons.mask(
        reasons.eq("") & working["confidence"].lt(config.min_confidence),
        "low_confidence",
    )
    for column, maximum, reason in [
        ("subject_text", config.max_subject_tokens, "subject_length"),
        ("relation_text", config.max_relation_tokens, "relation_length"),
        ("object_text", config.max_object_tokens, "object_length"),
    ]:
        token_counts = working[column].map(lambda value: len(TOKEN_RE.findall(str(value))))
        reasons = reasons.mask(
            reasons.eq("") & ((token_counts == 0) | (token_counts > maximum)),
            reason,
        )
    malformed = (
        working["subject_text"].str.contains(PLACEHOLDER_RE)
        | working["relation_text"].str.contains(PLACEHOLDER_RE)
        | working["object_text"].str.contains(PLACEHOLDER_RE)
    )
    reasons = reasons.mask(reasons.eq("") & malformed, "placeholder")
    same_arguments = working.apply(
        lambda row: _phrase_key(row["subject_text"]) == _phrase_key(row["object_text"]),
        axis=1,
    )
    reasons = reasons.mask(reasons.eq("") & same_arguments, "same_arguments")
    if config.drop_questions:
        reasons = reasons.mask(reasons.eq("") & working["is_question"], "question")
    if config.drop_both_pronoun_arguments:
        both_pronouns = working["subject_is_pronoun"] & working["object_is_pronoun"]
        reasons = reasons.mask(reasons.eq("") & both_pronouns, "both_arguments_pronouns")

    working["rejection_reason"] = reasons
    accepted = working[working["rejection_reason"].eq("")].copy()
    accepted["subject_key"] = accepted.apply(
        lambda row: entity_key(row["subject_text"], row["doc_id"]),
        axis=1,
    )
    accepted["object_key"] = accepted.apply(
        lambda row: entity_key(row["object_text"], row["doc_id"]),
        axis=1,
    )
    accepted["relation_key"] = accepted["relation_text"].map(_phrase_key)
    valid_keys = (
        accepted["subject_key"].ne("")
        & accepted["object_key"].ne("")
        & accepted["relation_key"].ne("")
    )
    working.loc[accepted.index[~valid_keys], "rejection_reason"] = "empty_normalized_phrase"
    accepted = accepted[valid_keys].copy()

    group_columns = ["doc_id", "subject_key", "relation_key", "object_key"]
    rows = []
    for _, group in accepted.groupby(group_columns, sort=False):
        best = group.sort_values("confidence", ascending=False).iloc[0]
        rows.append(
            {
                "doc_id": best["doc_id"],
                "title": best["title"],
                "artist": best["artist"],
                "subject": best["subject_text"],
                "relation": best["relation_text"],
                "object": best["object_text"],
                "subject_key": best["subject_key"],
                "relation_key": best["relation_key"],
                "object_key": best["object_key"],
                "confidence_max": float(group["confidence"].max()),
                "confidence_mean": float(group["confidence"].mean()),
                "extraction_count": int(len(group)),
                "evidence_occurrences": int(group["repeat_count"].fillna(1).sum()),
                "negated": bool(group["negated"].any()),
                "is_question": bool(group["is_question"].any()),
                "subject_is_pronoun": bool(group["subject_is_pronoun"].all()),
                "object_is_pronoun": bool(group["object_is_pronoun"].all()),
                "evidence_sentences": " || ".join(
                    dict.fromkeys(group["sentence_text"].astype(str))
                ),
                "sentence_ids": ",".join(dict.fromkeys(group["sentence_id"].astype(str))),
            }
        )
    collapsed = pd.DataFrame(rows)
    if not collapsed.empty:
        collapsed.insert(
            0,
            "triple_id",
            [
                stable_triple_id(
                    row["doc_id"],
                    row["subject_key"],
                    row["relation_key"],
                    row["object_key"],
                )
                for row in rows
            ],
        )
        collapsed = collapsed.sort_values(
            ["confidence_max", "evidence_occurrences"],
            ascending=[False, False],
        ).reset_index(drop=True)
    else:
        collapsed = pd.DataFrame(columns=ACCEPTED_TRIPLE_COLUMNS)

    rejected_counts = working.loc[working["rejection_reason"].ne(""), "rejection_reason"].value_counts()
    report: dict[str, int | float] = {
        "raw_triples": int(len(working)),
        "accepted_extractions": int(len(accepted)),
        "collapsed_triples": int(len(collapsed)),
        "rejected_extractions": int(working["rejection_reason"].ne("").sum()),
        "acceptance_rate": float(len(accepted) / len(working)) if len(working) else 0.0,
    }
    for reason, count in rejected_counts.items():
        report[f"rejected_{reason}"] = int(count)
    return collapsed, report


def build_narrative_graph(
    triples: pd.DataFrame,
) -> tuple[nx.MultiDiGraph, pd.DataFrame, pd.DataFrame]:
    """Build a heterogeneous artist-song-entity narrative graph."""
    graph = nx.MultiDiGraph(project="StanLyric", graph_type="lyric_narrative")
    if triples.empty:
        return graph, pd.DataFrame(), pd.DataFrame()

    relational_edges: dict[tuple[str, str, str], dict] = {}
    mentioned_entities: dict[tuple[str, str], dict] = {}
    song_rows = triples[["doc_id", "title", "artist"]].drop_duplicates()

    for song in song_rows.itertuples(index=False):
        artist_id = f"artist:{normalize_song_component(song.artist)}"
        song_id = f"song:{song.doc_id}"
        graph.add_node(
            artist_id,
            label=str(song.artist),
            node_type="artist",
        )
        graph.add_node(
            song_id,
            label=str(song.title),
            node_type="song",
            doc_id=str(song.doc_id),
            artist=str(song.artist),
        )
        graph.add_edge(
            artist_id,
            song_id,
            key=f"performs:{song.doc_id}",
            edge_type="performs",
            relation="performs",
            weight=1,
        )

    for row in triples.itertuples(index=False):
        source = f"entity:{row.subject_key}"
        target = f"entity:{row.object_key}"
        song_id = f"song:{row.doc_id}"
        graph.add_node(
            source,
            label=_entity_label(row.subject, row.subject_key, row.title),
            node_type=_entity_type(row.subject_key),
        )
        graph.add_node(
            target,
            label=_entity_label(row.object, row.object_key, row.title),
            node_type=_entity_type(row.object_key),
        )
        edge_key = (source, row.relation_key, target)
        edge = relational_edges.setdefault(
            edge_key,
            {
                "source": source,
                "target": target,
                "edge_type": "relation",
                "relation": row.relation,
                "relation_key": row.relation_key,
                "confidence_max": 0.0,
                "confidence_values": [],
                "occurrence_count": 0,
                "songs": [],
                "artists": [],
                "evidence": [],
                "negated": False,
            },
        )
        edge["confidence_max"] = max(edge["confidence_max"], row.confidence_max)
        edge["confidence_values"].append(row.confidence_mean)
        edge["occurrence_count"] += row.evidence_occurrences
        edge["songs"].append(f"{row.title} - {row.artist}")
        edge["artists"].append(row.artist)
        edge["evidence"].append(row.evidence_sentences)
        edge["negated"] = edge["negated"] or row.negated

        for entity_id in [source, target]:
            mention = mentioned_entities.setdefault(
                (song_id, entity_id),
                {
                    "source": song_id,
                    "target": entity_id,
                    "edge_type": "mentions",
                    "relation": "mentions",
                    "weight": 0,
                },
            )
            mention["weight"] += row.evidence_occurrences

    for index, edge in enumerate(relational_edges.values()):
        graph.add_edge(
            edge["source"],
            edge["target"],
            key=f"relation:{index}",
            edge_type="relation",
            relation=edge["relation"],
            relation_key=edge["relation_key"],
            confidence_max=float(edge["confidence_max"]),
            confidence_mean=float(np.mean(edge["confidence_values"])),
            occurrence_count=int(edge["occurrence_count"]),
            song_count=len(set(edge["songs"])),
            songs=" | ".join(dict.fromkeys(edge["songs"])),
            artists=" | ".join(dict.fromkeys(edge["artists"])),
            evidence=" || ".join(dict.fromkeys(edge["evidence"])),
            negated=bool(edge["negated"]),
        )
    for index, edge in enumerate(mentioned_entities.values()):
        graph.add_edge(
            edge["source"],
            edge["target"],
            key=f"mentions:{index}",
            edge_type="mentions",
            relation="mentions",
            weight=int(edge["weight"]),
        )

    nodes = pd.DataFrame(
        [{"node_id": node_id, **attributes} for node_id, attributes in graph.nodes(data=True)]
    )
    edges = pd.DataFrame(
        [
            {"source": source, "target": target, "edge_id": key, **attributes}
            for source, target, key, attributes in graph.edges(keys=True, data=True)
        ]
    )
    return graph, nodes, edges


def save_narrative_graph_artifacts(
    *,
    output_dir: str | Path,
    sentences: pd.DataFrame,
    raw_triples: pd.DataFrame,
    accepted_triples: pd.DataFrame,
    graph: nx.MultiDiGraph,
    nodes: pd.DataFrame,
    edges: pd.DataFrame,
    extraction_report: dict[str, int | float],
    sentence_config: LyricSentenceConfig,
    filter_config: TripleFilterConfig,
) -> dict[str, Path]:
    """Persist tabular, GraphML, and browser-friendly JSON graph artifacts."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "sentences": output_dir / "lyric_sentences.parquet",
        "raw_triples": output_dir / "openie_raw_triples.parquet",
        "accepted_triples": output_dir / "openie_accepted_triples.parquet",
        "nodes": output_dir / "narrative_graph_nodes.csv",
        "edges": output_dir / "narrative_graph_edges.csv",
        "graphml": output_dir / "narrative_graph.graphml",
        "json": output_dir / "narrative_graph.json",
        "report": output_dir / "openie_extraction_report.json",
    }
    sentences.to_parquet(paths["sentences"], index=False)
    raw_triples.to_parquet(paths["raw_triples"], index=False)
    accepted_triples.to_parquet(paths["accepted_triples"], index=False)
    nodes.to_csv(paths["nodes"], index=False)
    edges.to_csv(paths["edges"], index=False)
    nx.write_graphml(graph, paths["graphml"])
    paths["json"].write_text(
        json.dumps(
            {
                "metadata": {
                    **extraction_report,
                    "nodes": int(graph.number_of_nodes()),
                    "edges": int(graph.number_of_edges()),
                    "sentence_config": asdict(sentence_config),
                    "filter_config": asdict(filter_config),
                },
                "nodes": _json_records(nodes),
                "edges": _json_records(edges),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    paths["report"].write_text(
        json.dumps(
            {
                **extraction_report,
                "sentences": int(len(sentences)),
                "songs": int(sentences["doc_id"].nunique()) if len(sentences) else 0,
                "graph_nodes": int(graph.number_of_nodes()),
                "graph_edges": int(graph.number_of_edges()),
                "sentence_config": asdict(sentence_config),
                "filter_config": asdict(filter_config),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return paths


def select_songs(
    corpus: pd.DataFrame,
    identities: Sequence[tuple[str, str]],
) -> pd.DataFrame:
    """Select unique artist-title identities while preserving requested order."""
    rows = []
    for artist, title in identities:
        mask = corpus["artist"].map(normalize_song_component).eq(
            normalize_song_component(artist)
        ) & corpus["title"].map(normalize_song_component).eq(
            normalize_song_component(title)
        )
        matches = corpus.loc[mask]
        if len(matches) != 1:
            raise ValueError(
                f"Expected one match for {title!r} by {artist!r}; found {len(matches)}."
            )
        rows.append(matches.iloc[0])
    return pd.DataFrame(rows).reset_index(drop=True)


def entity_key(text: str, doc_id: str) -> str:
    phrase = _phrase_key(text)
    tokens = phrase.split()
    if not tokens:
        return ""
    token_set = set(tokens)
    if token_set <= FIRST_PERSON:
        return f"{doc_id}::narrator"
    if token_set <= SECOND_PERSON:
        return f"{doc_id}::addressee"
    if token_set <= THIRD_PERSON:
        return f"{doc_id}::pronoun::{tokens[0]}"
    return phrase


def stable_triple_id(
    doc_id: str,
    subject_key: str,
    relation_key: str,
    object_key: str,
) -> str:
    value = "\x1f".join([doc_id, subject_key, relation_key, object_key])
    return f"triple:{hashlib.sha1(value.encode('utf-8')).hexdigest()}"


def initialize_narrative_graph_database(path: str | Path) -> sqlite3.Connection:
    """Create a disk-backed graph database suitable for corpus-scale output."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=NORMAL;
        PRAGMA temp_store=FILE;

        CREATE TABLE IF NOT EXISTS nodes (
            node_id TEXT PRIMARY KEY,
            label TEXT NOT NULL,
            node_type TEXT NOT NULL,
            doc_id TEXT,
            artist TEXT
        );

        CREATE TABLE IF NOT EXISTS edges (
            edge_id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            target TEXT NOT NULL,
            edge_type TEXT NOT NULL,
            relation TEXT NOT NULL,
            relation_key TEXT,
            doc_id TEXT,
            title TEXT,
            artist TEXT,
            confidence_max REAL,
            confidence_mean REAL,
            occurrence_count INTEGER,
            extraction_count INTEGER,
            negated INTEGER,
            is_question INTEGER,
            evidence TEXT,
            sentence_ids TEXT,
            weight INTEGER
        );

        CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes(node_type);
        CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source);
        CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target);
        CREATE INDEX IF NOT EXISTS idx_edges_type ON edges(edge_type);
        CREATE INDEX IF NOT EXISTS idx_edges_doc_id ON edges(doc_id);
        """
    )
    return connection


def ingest_narrative_graph_batch(
    connection: sqlite3.Connection,
    songs: pd.DataFrame,
    triples: pd.DataFrame,
) -> None:
    """Idempotently add a song batch and its accepted relations to SQLite."""
    required_song_columns = {"doc_id", "title", "artist"}
    missing = required_song_columns - set(songs.columns)
    if missing:
        raise ValueError(f"Song batch is missing columns: {sorted(missing)}")

    node_rows: dict[str, tuple] = {}
    edge_rows: dict[str, tuple] = {}
    for song in songs.itertuples(index=False):
        doc_id = str(song.doc_id)
        title = str(song.title)
        artist = str(song.artist)
        artist_id = f"artist:{normalize_song_component(artist)}"
        song_id = f"song:{doc_id}"
        node_rows[artist_id] = (artist_id, artist, "artist", None, None)
        node_rows[song_id] = (song_id, title, "song", doc_id, artist)
        edge_id = f"performs:{doc_id}"
        edge_rows[edge_id] = (
            edge_id,
            artist_id,
            song_id,
            "performs",
            "performs",
            None,
            doc_id,
            title,
            artist,
            None,
            None,
            None,
            None,
            0,
            0,
            None,
            None,
            1,
        )

    mention_weights: dict[tuple[str, str], int] = {}
    for row in triples.itertuples(index=False):
        source = f"entity:{row.subject_key}"
        target = f"entity:{row.object_key}"
        song_id = f"song:{row.doc_id}"
        node_rows[source] = (
            source,
            _entity_label(row.subject, row.subject_key, row.title),
            _entity_type(row.subject_key),
            None,
            None,
        )
        node_rows[target] = (
            target,
            _entity_label(row.object, row.object_key, row.title),
            _entity_type(row.object_key),
            None,
            None,
        )
        edge_rows[str(row.triple_id)] = (
            str(row.triple_id),
            source,
            target,
            "relation",
            str(row.relation),
            str(row.relation_key),
            str(row.doc_id),
            str(row.title),
            str(row.artist),
            float(row.confidence_max),
            float(row.confidence_mean),
            int(row.evidence_occurrences),
            int(row.extraction_count),
            int(bool(row.negated)),
            int(bool(row.is_question)),
            str(row.evidence_sentences),
            str(row.sentence_ids),
            None,
        )
        for entity_id in (source, target):
            key = (song_id, entity_id)
            mention_weights[key] = mention_weights.get(key, 0) + int(
                row.evidence_occurrences
            )

    for (song_id, entity_id), weight in mention_weights.items():
        doc_id = song_id.removeprefix("song:")
        digest = hashlib.sha1(entity_id.encode("utf-8")).hexdigest()
        edge_id = f"mentions:{doc_id}:{digest}"
        edge_rows[edge_id] = (
            edge_id,
            song_id,
            entity_id,
            "mentions",
            "mentions",
            None,
            doc_id,
            None,
            None,
            None,
            None,
            None,
            None,
            0,
            0,
            None,
            None,
            weight,
        )

    connection.executemany(
        """
        INSERT OR IGNORE INTO nodes
        (node_id, label, node_type, doc_id, artist)
        VALUES (?, ?, ?, ?, ?)
        """,
        node_rows.values(),
    )
    connection.executemany(
        """
        INSERT OR REPLACE INTO edges
        (
            edge_id, source, target, edge_type, relation, relation_key,
            doc_id, title, artist, confidence_max, confidence_mean,
            occurrence_count, extraction_count, negated, is_question,
            evidence, sentence_ids, weight
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        edge_rows.values(),
    )
    connection.commit()


def export_narrative_graph_database(
    connection: sqlite3.Connection,
    output_dir: str | Path,
    chunk_size: int = 100_000,
) -> dict[str, Path]:
    """Export SQLite graph tables to compact Parquet without loading them all."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    node_path = output_dir / "narrative_graph_nodes.parquet"
    edge_path = output_dir / "narrative_graph_edges.parquet"
    node_schema = pa.schema(
        [
            ("node_id", pa.string()),
            ("label", pa.string()),
            ("node_type", pa.string()),
            ("doc_id", pa.string()),
            ("artist", pa.string()),
        ]
    )
    edge_schema = pa.schema(
        [
            ("edge_id", pa.string()),
            ("source", pa.string()),
            ("target", pa.string()),
            ("edge_type", pa.string()),
            ("relation", pa.string()),
            ("relation_key", pa.string()),
            ("doc_id", pa.string()),
            ("title", pa.string()),
            ("artist", pa.string()),
            ("confidence_max", pa.float64()),
            ("confidence_mean", pa.float64()),
            ("occurrence_count", pa.int64()),
            ("extraction_count", pa.int64()),
            ("negated", pa.int64()),
            ("is_question", pa.int64()),
            ("evidence", pa.string()),
            ("sentence_ids", pa.string()),
            ("weight", pa.int64()),
        ]
    )
    _export_sqlite_query_to_parquet(
        connection,
        "SELECT * FROM nodes ORDER BY node_id",
        node_path,
        node_schema,
        chunk_size,
    )
    _export_sqlite_query_to_parquet(
        connection,
        "SELECT * FROM edges ORDER BY edge_id",
        edge_path,
        edge_schema,
        chunk_size,
    )
    return {"nodes": node_path, "edges": edge_path}


def narrative_graph_database_counts(
    connection: sqlite3.Connection,
) -> dict[str, int]:
    counts = {
        "graph_nodes": int(connection.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]),
        "graph_edges": int(connection.execute("SELECT COUNT(*) FROM edges").fetchone()[0]),
    }
    for edge_type, count in connection.execute(
        "SELECT edge_type, COUNT(*) FROM edges GROUP BY edge_type"
    ):
        counts[f"{edge_type}_edges"] = int(count)
    for node_type, count in connection.execute(
        "SELECT node_type, COUNT(*) FROM nodes GROUP BY node_type"
    ):
        counts[f"{node_type}_nodes"] = int(count)
    return counts


def _export_sqlite_query_to_parquet(
    connection: sqlite3.Connection,
    query: str,
    path: Path,
    schema: pa.Schema,
    chunk_size: int,
) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    writer = pq.ParquetWriter(temporary, schema=schema, compression="zstd")
    try:
        for chunk in pd.read_sql_query(query, connection, chunksize=chunk_size):
            table = pa.Table.from_pandas(
                chunk,
                schema=schema,
                preserve_index=False,
                safe=False,
            )
            writer.write_table(table)
    finally:
        writer.close()
    temporary.replace(path)


def _song_sentence_candidates(
    lyrics: str,
    config: LyricSentenceConfig,
) -> list[dict]:
    blocks = re.split(r"\n\s*\n", str(lyrics).replace("\r\n", "\n").replace("\r", "\n"))
    candidates = []
    absolute_line = 0
    for stanza_index, block in enumerate(blocks):
        raw_lines = block.splitlines()
        lines = []
        for raw_line in raw_lines:
            absolute_line += 1
            line = re.sub(r"\s+", " ", raw_line).strip()
            if not line or SECTION_HEADER_RE.match(line):
                continue
            if config.drop_vocalizations and VOCALIZATION_RE.fullmatch(line):
                continue
            lines.extend(
                (absolute_line, piece)
                for piece in _split_long_text(line, config.max_chars)
            )
        current: list[tuple[int, str]] = []
        for line_number, line in lines:
            prospective = " ".join([item[1] for item in current] + [line])
            if current and (
                len(current) >= config.max_lines or len(prospective) > config.max_chars
            ):
                _append_candidate(candidates, current, stanza_index, config)
                current = []
            current.append((line_number, line))
            if re.search(r"[.!?]\s*$", line) and len(TOKEN_RE.findall(prospective)) >= config.min_tokens:
                _append_candidate(candidates, current, stanza_index, config)
                current = []
        _append_candidate(candidates, current, stanza_index, config)
    return candidates


def _append_candidate(
    candidates: list[dict],
    lines: list[tuple[int, str]],
    stanza_index: int,
    config: LyricSentenceConfig,
) -> None:
    if not lines:
        return
    text = " ".join(line for _, line in lines)
    if len(TOKEN_RE.findall(text)) < config.min_tokens:
        return
    if text[-1:] not in ".!?":
        text += "."
    candidates.append(
        {
            "sentence_text": text,
            "stanza_index": stanza_index,
            "line_start": lines[0][0],
            "line_end": lines[-1][0],
        }
    )


def _split_long_text(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    sentence_fragments = re.split(r"(?<=[.!?])\s+", text)
    pieces: list[str] = []
    current = ""
    for fragment in sentence_fragments:
        if len(fragment) <= max_chars:
            prospective = f"{current} {fragment}".strip()
            if current and len(prospective) > max_chars:
                pieces.append(current)
                current = fragment
            else:
                current = prospective
            continue

        if current:
            pieces.append(current)
            current = ""
        word_chunk = ""
        for word in fragment.split():
            prospective = f"{word_chunk} {word}".strip()
            if word_chunk and len(prospective) > max_chars:
                pieces.append(word_chunk)
                word_chunk = word
            elif len(word) > max_chars:
                if word_chunk:
                    pieces.append(word_chunk)
                    word_chunk = ""
                pieces.extend(
                    word[index : index + max_chars]
                    for index in range(0, len(word), max_chars)
                )
            else:
                word_chunk = prospective
        if word_chunk:
            pieces.append(word_chunk)
    if current:
        pieces.append(current)
    return pieces


def _sentence_key(text: str) -> str:
    return normalize_song_component(text)


def _phrase_key(text: str) -> str:
    phrase = normalize_song_component(text)
    tokens = phrase.split()
    while tokens and tokens[0] in DETERMINERS:
        tokens.pop(0)
    return " ".join(tokens)


def _is_pronoun_only(text: str) -> bool:
    tokens = set(_phrase_key(text).split())
    return bool(tokens) and tokens <= (FIRST_PERSON | SECOND_PERSON | THIRD_PERSON)


def _entity_type(key: str) -> str:
    if key.endswith("::narrator"):
        return "narrator"
    if key.endswith("::addressee"):
        return "addressee"
    if "::pronoun::" in key:
        return "pronoun"
    return "entity"


def _entity_label(text: str, key: str, title: str) -> str:
    node_type = _entity_type(key)
    if node_type == "narrator":
        return f"Narrator ({title})"
    if node_type == "addressee":
        return f"Addressee ({title})"
    if node_type == "pronoun":
        return f"{text} ({title})"
    return str(text)


def _empty_filter_report() -> dict[str, int | float]:
    return {
        "raw_triples": 0,
        "accepted_extractions": 0,
        "collapsed_triples": 0,
        "rejected_extractions": 0,
        "acceptance_rate": 0.0,
    }


def _json_records(frame: pd.DataFrame) -> list[dict]:
    if frame.empty:
        return []
    return json.loads(frame.to_json(orient="records"))
