import json

from src.openie_explorer import OpenIEExplorer, build_local_index
from src.openie_graph import initialize_narrative_graph_database


def _make_graph_dir(tmp_path):
    graph_dir = tmp_path / "openie_graph_full"
    graph_dir.mkdir()
    database = graph_dir / "narrative_graph.sqlite"
    connection = initialize_narrative_graph_database(database)
    try:
        connection.executemany(
            """
            INSERT INTO nodes (node_id, label, node_type, doc_id, artist)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                ("artist:example", "Example Artist", "artist", None, None),
                ("song:song-1", "Example Song", "song", "song-1", "Example Artist"),
                ("entity:love", "love", "entity", None, None),
                ("entity:heart", "heart", "entity", None, None),
                ("entity:song-1::pronoun::it", "it", "pronoun", None, None),
            ],
        )
        connection.executemany(
            """
            INSERT INTO edges (
                edge_id, source, target, edge_type, relation, relation_key,
                doc_id, title, artist, confidence_max, confidence_mean,
                occurrence_count, extraction_count, negated, is_question,
                evidence, sentence_ids, weight
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    "performs:song-1",
                    "artist:example",
                    "song:song-1",
                    "performs",
                    "performs",
                    None,
                    "song-1",
                    "Example Song",
                    "Example Artist",
                    None,
                    None,
                    None,
                    None,
                    0,
                    0,
                    None,
                    None,
                    1,
                ),
                (
                    "mentions:song-1:love",
                    "song:song-1",
                    "entity:love",
                    "mentions",
                    "mentions",
                    None,
                    "song-1",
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
                    3,
                ),
                (
                    "mentions:song-1:heart",
                    "song:song-1",
                    "entity:heart",
                    "mentions",
                    "mentions",
                    None,
                    "song-1",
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
                    2,
                ),
                (
                    "triple:1",
                    "entity:love",
                    "entity:heart",
                    "relation",
                    "holds",
                    "hold",
                    "song-1",
                    "Example Song",
                    "Example Artist",
                    0.95,
                    0.93,
                    4,
                    1,
                    0,
                    0,
                    "Love holds my heart.",
                    "song-1_s0001",
                    None,
                ),
            ],
        )
        connection.commit()
    finally:
        connection.close()

    (graph_dir / "openie_extraction_report.json").write_text(
        json.dumps(
            {
                "songs": 1,
                "sentences": 1,
                "raw_triples": 1,
                "collapsed_triples": 1,
                "graph_nodes": 5,
                "graph_edges": 4,
                "acceptance_rate": 1.0,
            }
        ),
        encoding="utf-8",
    )
    (graph_dir / "manifest.json").write_text(
        json.dumps({"pipeline_version": 3}),
        encoding="utf-8",
    )
    return graph_dir


def test_openie_explorer_reads_song_graph_without_index(tmp_path):
    graph_dir = _make_graph_dir(tmp_path)
    explorer = OpenIEExplorer(graph_dir=graph_dir, index_database=None)

    hits = explorer.search_songs("example", limit=5)
    payload = explorer.song_graph("song-1", limit_entities=5, limit_triples=5)

    assert hits[0]["doc_id"] == "song-1"
    assert payload["graph"]["node_count"] == 4
    assert payload["graph"]["edge_count"] == 4
    assert payload["triples"][0]["evidence_preview"] == "Love holds my heart."


def test_openie_explorer_index_adds_global_summaries(tmp_path):
    graph_dir = _make_graph_dir(tmp_path)
    index_database = tmp_path / "index" / "narrative_explorer.sqlite"
    build_local_index(graph_dir, index_database, overwrite=True)
    explorer = OpenIEExplorer(graph_dir=graph_dir, index_database=index_database)

    overview = explorer.overview()
    entity_hits = explorer.search_entities("heart")
    relation_hits = explorer.search_relations("hold")

    assert overview["index_available"] is True
    assert overview["top_relations"][0]["relation_key"] == "hold"
    assert entity_hits[0]["label"] == "heart"
    assert relation_hits[0]["song_count"] == 1
