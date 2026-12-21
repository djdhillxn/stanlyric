import json

import pandas as pd

from src.openie_graph import (
    LyricSentenceConfig,
    TripleFilterConfig,
    build_narrative_graph,
    entity_key,
    export_narrative_graph_database,
    filter_and_collapse_triples,
    ingest_narrative_graph_batch,
    initialize_narrative_graph_database,
    narrative_graph_database_counts,
    prepare_lyric_sentences,
    read_openie_output,
    save_narrative_graph_artifacts,
)


def _corpus():
    return pd.DataFrame(
        [
            {
                "doc_id": "song-1",
                "title": "Example Song",
                "artist": "Example Artist",
                "lyrics": (
                    "[Chorus]\n"
                    "Annie are you okay?\n"
                    "Will you tell us that you're okay?\n\n"
                    "He came into her apartment.\n\n"
                    "[Chorus]\n"
                    "Annie are you okay?\n"
                    "Will you tell us that you're okay?\n"
                ),
            }
        ]
    )


def _raw_output(path):
    rows = [
        {
            "sentence_id": "song-1_s0001",
            "confidence": 0.91,
            "subject": "Annie",
            "relation": "are",
            "object": "okay",
            "subject_lemma": "Annie",
            "relation_lemma": "be",
            "object_lemma": "okay",
        },
        {
            "sentence_id": "song-1_s0003",
            "confidence": 0.87,
            "subject": "He",
            "relation": "came into",
            "object": "her apartment",
            "subject_lemma": "he",
            "relation_lemma": "come into",
            "object_lemma": "she apartment",
        },
        {
            "sentence_id": "song-1_s0003",
            "confidence": 0.20,
            "subject": "He",
            "relation": "saw",
            "object": "her",
            "subject_lemma": "he",
            "relation_lemma": "see",
            "object_lemma": "she",
        },
    ]
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)


def test_sentence_preparation_collapses_repeated_lyric_passages():
    sentences = prepare_lyric_sentences(
        _corpus(),
        LyricSentenceConfig(min_tokens=3, max_lines=2),
    )

    assert len(sentences) == 3
    repeated = sentences[sentences["sentence_text"].str.startswith("Annie")]
    assert repeated.iloc[0]["repeat_count"] == 2
    assert not sentences["sentence_text"].str.contains(r"\[Chorus\]").any()


def test_sentence_preparation_splits_single_line_full_song_text():
    corpus = _corpus()
    corpus.loc[0, "lyrics"] = " ".join(["word"] * 240)
    config = LyricSentenceConfig(min_tokens=3, max_lines=3, max_chars=120)

    sentences = prepare_lyric_sentences(corpus, config)

    assert sentences["repeat_count"].sum() > 1
    assert sentences["sentence_text"].str.len().max() <= 121


def test_openie_filtering_preserves_provenance_and_scopes_pronouns(tmp_path):
    sentences = prepare_lyric_sentences(
        _corpus(),
        LyricSentenceConfig(min_tokens=3, max_lines=2),
    )
    output_path = tmp_path / "raw.tsv"
    _raw_output(output_path)

    raw = read_openie_output(output_path, sentences)
    accepted, report = filter_and_collapse_triples(
        raw,
        TripleFilterConfig(min_confidence=0.55),
    )

    assert report["raw_triples"] == 3
    assert report["accepted_extractions"] == 2
    assert report["rejected_low_confidence"] == 1
    assert (
        accepted.loc[accepted["subject"] == "Annie", "evidence_occurrences"].iloc[0]
        == 2
    )
    assert entity_key("I", "song-1") == "song-1::narrator"
    assert entity_key("you", "song-1") == "song-1::addressee"
    assert entity_key("he", "song-1") == "song-1::pronoun::he"


def test_graph_and_artifacts_include_song_artist_and_relation_layers(tmp_path):
    sentences = prepare_lyric_sentences(
        _corpus(),
        LyricSentenceConfig(min_tokens=3, max_lines=2),
    )
    output_path = tmp_path / "raw.tsv"
    _raw_output(output_path)
    raw = read_openie_output(output_path, sentences)
    accepted, report = filter_and_collapse_triples(raw)
    graph, nodes, edges = build_narrative_graph(accepted)

    assert set(nodes["node_type"]) >= {"artist", "song", "entity", "pronoun"}
    assert set(edges["edge_type"]) == {"performs", "mentions", "relation"}
    relation_edges = edges[edges["edge_type"] == "relation"]
    assert set(relation_edges["relation_key"]) == {"be", "come into"}

    paths = save_narrative_graph_artifacts(
        output_dir=tmp_path / "artifacts",
        sentences=sentences,
        raw_triples=raw,
        accepted_triples=accepted,
        graph=graph,
        nodes=nodes,
        edges=edges,
        extraction_report=report,
        sentence_config=LyricSentenceConfig(min_tokens=3, max_lines=2),
        filter_config=TripleFilterConfig(),
    )
    payload = json.loads(paths["json"].read_text())

    assert all(path.exists() for path in paths.values())
    assert payload["metadata"]["nodes"] == graph.number_of_nodes()
    assert len(payload["edges"]) == graph.number_of_edges()


def test_disk_backed_graph_is_idempotent_and_exports_parquet(tmp_path):
    sentences = prepare_lyric_sentences(
        _corpus(),
        LyricSentenceConfig(min_tokens=3, max_lines=2),
    )
    output_path = tmp_path / "raw.tsv"
    _raw_output(output_path)
    raw = read_openie_output(output_path, sentences)
    accepted, _ = filter_and_collapse_triples(raw)

    connection = initialize_narrative_graph_database(tmp_path / "graph.sqlite")
    try:
        ingest_narrative_graph_batch(connection, _corpus(), accepted)
        first_counts = narrative_graph_database_counts(connection)
        ingest_narrative_graph_batch(connection, _corpus(), accepted)
        second_counts = narrative_graph_database_counts(connection)
        paths = export_narrative_graph_database(connection, tmp_path / "exports")
    finally:
        connection.close()

    assert first_counts == second_counts
    assert first_counts["performs_edges"] == 1
    assert first_counts["relation_edges"] == 2
    assert first_counts["mentions_edges"] == 4
    assert len(pd.read_parquet(paths["nodes"])) == first_counts["graph_nodes"]
    assert len(pd.read_parquet(paths["edges"])) == first_counts["graph_edges"]
