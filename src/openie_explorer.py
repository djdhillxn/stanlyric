"""Local exploration helpers for the full Stanford OpenIE narrative graph."""

import json
import math
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path


DEFAULT_GRAPH_DIR = Path("stanlyric_colab/outputs/openie_graph_full")
DEFAULT_INDEX_DIR = Path("outputs/openie_explorer_index")
DEFAULT_INDEX_DATABASE = DEFAULT_INDEX_DIR / "narrative_explorer.sqlite"

ENTITY_TYPES = {"entity", "narrator", "addressee", "pronoun"}
GENERIC_RELATION_KEYS = {
    "be",
    "do",
    "get",
    "go",
    "got",
    "have",
    "know",
    "let",
    "make",
    "say",
    "see",
    "take",
    "tell",
    "think",
    "want",
}


class OpenIEExplorer:
    """Read-only query layer for the corpus-scale narrative graph artifacts."""

    def __init__(
        self,
        graph_dir=DEFAULT_GRAPH_DIR,
        index_database=DEFAULT_INDEX_DATABASE,
    ):
        self.graph_dir = Path(graph_dir)
        self.database_path = self.graph_dir / "narrative_graph.sqlite"
        self.report_path = self.graph_dir / "openie_extraction_report.json"
        self.manifest_path = self.graph_dir / "manifest.json"
        self.index_database = Path(index_database) if index_database else None
        if not self.database_path.exists():
            raise FileNotFoundError(
                f"OpenIE graph database does not exist: {self.database_path}"
            )

    @contextmanager
    def connection(self):
        connection = sqlite3.connect(self.database_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
        try:
            yield connection
        finally:
            connection.close()

    def index_connection(self):
        if not self.index_database or not self.index_database.exists():
            return None
        connection = sqlite3.connect(self.index_database)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
        return connection

    def has_index(self):
        return bool(self.index_database and self.index_database.exists())

    def overview(self, top_n=20):
        with self.connection() as connection:
            node_counts = rows(
                connection.execute(
                    """
                    SELECT node_type, COUNT(*) AS count
                    FROM nodes
                    GROUP BY node_type
                    ORDER BY count DESC
                    """
                )
            )
            edge_counts = rows(
                connection.execute(
                    """
                    SELECT edge_type, COUNT(*) AS count
                    FROM edges
                    GROUP BY edge_type
                    ORDER BY count DESC
                    """
                )
            )

        report = read_json(self.report_path)
        manifest = read_json(self.manifest_path)
        if self.has_index():
            top_relations = self.top_relations(limit=top_n)
            top_entities = self.top_entities(limit=top_n, include_pronouns=False)
            confidence_bins = self.confidence_histogram()
        else:
            top_relations = []
            top_entities = []
            confidence_bins = []
        return {
            "graph_dir": str(self.graph_dir),
            "database": str(self.database_path),
            "index_database": str(self.index_database)
            if self.index_database and self.index_database.exists()
            else None,
            "report": report,
            "manifest": manifest,
            "node_counts": node_counts,
            "edge_counts": edge_counts,
            "top_relations": top_relations,
            "top_entities": top_entities,
            "confidence_bins": confidence_bins,
            "index_available": self.has_index(),
        }

    def search_songs(self, query, limit=25):
        query = normalize_query(query)
        limit = clean_limit(limit, default=25, maximum=100)
        if not query:
            return []

        index = self.index_connection()
        if index is not None:
            try:
                result = rows(
                    index.execute(
                        """
                        SELECT doc_id, title, artist, accepted_triples,
                               mentioned_entities, confidence_mean
                        FROM song_summary
                        WHERE lower(title) LIKE ?
                           OR lower(artist) LIKE ?
                           OR lower(doc_id) LIKE ?
                        ORDER BY
                          CASE
                            WHEN lower(title) = ? THEN 0
                            WHEN lower(title) LIKE ? THEN 1
                            WHEN lower(artist) LIKE ? THEN 2
                            ELSE 3
                          END,
                          accepted_triples DESC,
                          title
                        LIMIT ?
                        """,
                        (
                            like(query),
                            like(query),
                            like(query),
                            query,
                            f"{query}%",
                            f"{query}%",
                            limit,
                        ),
                    )
                )
                index.close()
                return result
            except sqlite3.Error:
                index.close()

        with self.connection() as connection:
            return rows(
                connection.execute(
                    """
                    SELECT doc_id, label AS title, artist
                    FROM nodes
                    WHERE node_type = 'song'
                      AND (
                        lower(label) LIKE ?
                        OR lower(artist) LIKE ?
                        OR lower(doc_id) LIKE ?
                      )
                    ORDER BY
                      CASE
                        WHEN lower(label) = ? THEN 0
                        WHEN lower(label) LIKE ? THEN 1
                        WHEN lower(artist) LIKE ? THEN 2
                        ELSE 3
                      END,
                      label
                    LIMIT ?
                    """,
                    (
                        like(query),
                        like(query),
                        like(query),
                        query,
                        f"{query}%",
                        f"{query}%",
                        limit,
                    ),
                )
            )

    def search_entities(self, query, limit=25, include_pronouns=False):
        query = normalize_query(query)
        limit = clean_limit(limit, default=25, maximum=100)
        if not query:
            return []

        index = self.index_connection()
        if index is not None:
            try:
                clauses = ["lower(label) LIKE ?"]
                parameters = [like(query)]
                if not include_pronouns:
                    clauses.append("node_type != 'pronoun'")
                result = rows(
                    index.execute(
                        f"""
                        SELECT node_id, label, node_type, song_count,
                               mention_weight, relation_degree
                        FROM entity_summary
                        WHERE {' AND '.join(clauses)}
                        ORDER BY mention_weight DESC, relation_degree DESC, label
                        LIMIT ?
                        """,
                        [*parameters, limit],
                    )
                )
                index.close()
                return result
            except sqlite3.Error:
                index.close()

        with self.connection() as connection:
            clauses = [
                "n.node_type IN ('entity', 'narrator', 'addressee', 'pronoun')",
                "lower(n.label) LIKE ?",
            ]
            parameters = [like(query)]
            if not include_pronouns:
                clauses.append("n.node_type != 'pronoun'")
            return rows(
                connection.execute(
                    f"""
                    SELECT n.node_id, n.label, n.node_type,
                           COUNT(DISTINCT e.doc_id) AS song_count,
                           COALESCE(SUM(e.weight), 0) AS mention_weight
                    FROM nodes n
                    LEFT JOIN edges e
                      ON e.target = n.node_id
                     AND e.edge_type = 'mentions'
                    WHERE {' AND '.join(clauses)}
                    GROUP BY n.node_id, n.label, n.node_type
                    ORDER BY mention_weight DESC, song_count DESC, n.label
                    LIMIT ?
                    """,
                    [*parameters, limit],
                )
            )

    def search_relations(self, query, limit=25):
        query = normalize_query(query)
        limit = clean_limit(limit, default=25, maximum=100)
        if not query:
            return self.top_relations(limit=limit)

        index = self.index_connection()
        if index is not None:
            try:
                result = rows(
                    index.execute(
                        """
                        SELECT relation_key, relation, triple_count, song_count,
                               artist_count, occurrence_count, confidence_mean
                        FROM relation_summary
                        WHERE lower(relation_key) LIKE ?
                           OR lower(relation) LIKE ?
                        ORDER BY occurrence_count DESC, triple_count DESC
                        LIMIT ?
                        """,
                        (like(query), like(query), limit),
                    )
                )
                index.close()
                return result
            except sqlite3.Error:
                index.close()

        with self.connection() as connection:
            return rows(
                connection.execute(
                    """
                    SELECT relation_key,
                           relation_key AS relation,
                           COUNT(*) AS triple_count,
                           COUNT(DISTINCT doc_id) AS song_count,
                           COUNT(DISTINCT artist) AS artist_count,
                           COALESCE(SUM(occurrence_count), 0) AS occurrence_count,
                           AVG(confidence_mean) AS confidence_mean
                    FROM edges
                    WHERE edge_type = 'relation'
                      AND (
                        lower(relation_key) LIKE ?
                        OR lower(relation) LIKE ?
                      )
                    GROUP BY relation_key
                    ORDER BY occurrence_count DESC, triple_count DESC
                    LIMIT ?
                    """,
                    (like(query), like(query), limit),
                )
            )

    def top_relations(self, limit=20):
        limit = clean_limit(limit, default=20, maximum=100)
        index = self.index_connection()
        if index is not None:
            try:
                result = rows(
                    index.execute(
                        """
                        SELECT relation_key, relation, triple_count, song_count,
                               artist_count, occurrence_count, confidence_mean
                        FROM relation_summary
                        ORDER BY occurrence_count DESC, triple_count DESC
                        LIMIT ?
                        """,
                        (limit,),
                    )
                )
                index.close()
                return result
            except sqlite3.Error:
                index.close()

        return []

    def top_relations_from_source(self, limit=20):
        limit = clean_limit(limit, default=20, maximum=100)
        with self.connection() as connection:
            return rows(
                connection.execute(
                    """
                    SELECT relation_key,
                           relation_key AS relation,
                           COUNT(*) AS triple_count,
                           COUNT(DISTINCT doc_id) AS song_count,
                           COUNT(DISTINCT artist) AS artist_count,
                           COALESCE(SUM(occurrence_count), 0) AS occurrence_count,
                           AVG(confidence_mean) AS confidence_mean
                    FROM edges
                    WHERE edge_type = 'relation'
                    GROUP BY relation_key
                    ORDER BY occurrence_count DESC, triple_count DESC
                    LIMIT ?
                    """,
                    (limit,),
                )
            )

    def top_entities(self, limit=20, include_pronouns=False):
        limit = clean_limit(limit, default=20, maximum=100)
        index = self.index_connection()
        if index is not None:
            try:
                clauses = []
                if not include_pronouns:
                    clauses.append("node_type != 'pronoun'")
                where = "WHERE " + " AND ".join(clauses) if clauses else ""
                result = rows(
                    index.execute(
                        f"""
                        SELECT node_id, label, node_type, song_count,
                               mention_weight, relation_degree
                        FROM entity_summary
                        {where}
                        ORDER BY mention_weight DESC, song_count DESC
                        LIMIT ?
                        """,
                        (limit,),
                    )
                )
                index.close()
                return result
            except sqlite3.Error:
                index.close()

        return []

    def top_entities_from_source(self, limit=20, include_pronouns=False):
        limit = clean_limit(limit, default=20, maximum=100)
        with self.connection() as connection:
            clauses = [
                "n.node_type IN ('entity', 'narrator', 'addressee', 'pronoun')"
            ]
            if not include_pronouns:
                clauses.append("n.node_type != 'pronoun'")
            return rows(
                connection.execute(
                    f"""
                    SELECT n.node_id, n.label, n.node_type,
                           COUNT(DISTINCT e.doc_id) AS song_count,
                           COALESCE(SUM(e.weight), 0) AS mention_weight
                    FROM nodes n
                    JOIN edges e
                      ON e.target = n.node_id
                     AND e.edge_type = 'mentions'
                    WHERE {' AND '.join(clauses)}
                    GROUP BY n.node_id, n.label, n.node_type
                    ORDER BY mention_weight DESC, song_count DESC
                    LIMIT ?
                    """,
                    (limit,),
                )
            )

    def confidence_histogram(self, bins=20):
        bins = clean_limit(bins, default=20, maximum=100)
        index = self.index_connection()
        if index is not None:
            try:
                result = rows(
                    index.execute(
                        """
                        SELECT bin, count
                        FROM confidence_histogram
                        ORDER BY bin
                        """
                    )
                )
                index.close()
                return result
            except sqlite3.Error:
                index.close()

        return []

    def confidence_histogram_from_source(self, bins=20):
        bins = clean_limit(bins, default=20, maximum=100)
        with self.connection() as connection:
            return rows(
                connection.execute(
                    """
                    SELECT ROUND(confidence_mean * ?) / ? AS bin,
                           COUNT(*) AS count
                    FROM edges
                    WHERE edge_type = 'relation'
                      AND confidence_mean IS NOT NULL
                    GROUP BY bin
                    ORDER BY bin
                    """,
                    (bins, bins),
                )
            )

    def song_detail(
        self,
        doc_id,
        min_confidence=0.55,
        limit_triples=75,
        include_pronouns=True,
        hide_generic_relations=False,
    ):
        doc_id = str(doc_id)
        song = self.song(doc_id)
        if song is None:
            raise LookupError(f"Song not found: {doc_id}")
        triples = self.song_triples(
            doc_id,
            min_confidence=min_confidence,
            limit=limit_triples,
            include_pronouns=include_pronouns,
            hide_generic_relations=hide_generic_relations,
        )
        entities = self.song_entities(
            doc_id,
            limit=60,
            include_pronouns=include_pronouns,
        )
        stats = self.song_stats(doc_id)
        return {
            "song": song,
            "stats": stats,
            "triples": triples,
            "entities": entities,
        }

    def song(self, doc_id):
        with self.connection() as connection:
            row = connection.execute(
                """
                SELECT node_id, doc_id, label AS title, artist
                FROM nodes
                WHERE node_type = 'song' AND doc_id = ?
                LIMIT 1
                """,
                (str(doc_id),),
            ).fetchone()
            return dict(row) if row else None

    def song_stats(self, doc_id):
        with self.connection() as connection:
            row = connection.execute(
                """
                SELECT
                  COUNT(*) AS accepted_triples,
                  COUNT(DISTINCT relation_key) AS relation_keys,
                  COUNT(DISTINCT source) + COUNT(DISTINCT target) AS relation_nodes,
                  COALESCE(SUM(occurrence_count), 0) AS evidence_occurrences,
                  AVG(confidence_mean) AS confidence_mean,
                  SUM(CASE WHEN negated THEN 1 ELSE 0 END) AS negated_triples
                FROM edges
                WHERE edge_type = 'relation'
                  AND doc_id = ?
                """,
                (str(doc_id),),
            ).fetchone()
            relation_stats = dict(row)
            row = connection.execute(
                """
                SELECT COUNT(*) AS mentioned_entities,
                       COALESCE(SUM(weight), 0) AS mention_weight
                FROM edges
                WHERE edge_type = 'mentions'
                  AND doc_id = ?
                """,
                (str(doc_id),),
            ).fetchone()
            mention_stats = dict(row)
        return clean_numbers({**relation_stats, **mention_stats})

    def song_entities(self, doc_id, limit=60, include_pronouns=True):
        limit = clean_limit(limit, default=60, maximum=300)
        clauses = ["e.edge_type = 'mentions'", "e.source = ?"]
        parameters = [f"song:{doc_id}"]
        if not include_pronouns:
            clauses.append("n.node_type != 'pronoun'")
        with self.connection() as connection:
            return clean_records(
                rows(
                    connection.execute(
                        f"""
                        SELECT n.node_id, n.label, n.node_type,
                               e.weight AS mention_weight
                        FROM edges e
                        JOIN nodes n ON n.node_id = e.target
                        WHERE {' AND '.join(clauses)}
                        ORDER BY e.weight DESC, n.label
                        LIMIT ?
                        """,
                        [*parameters, limit],
                    )
                )
            )

    def song_triples(
        self,
        doc_id,
        min_confidence=0.55,
        limit=100,
        include_pronouns=True,
        hide_generic_relations=False,
        relation_query=None,
    ):
        limit = clean_limit(limit, default=100, maximum=500)
        min_confidence = clean_float(min_confidence, default=0.55, minimum=0.0)
        clauses = [
            "e.edge_type = 'relation'",
            "e.doc_id = ?",
            "COALESCE(e.confidence_mean, 0) >= ?",
        ]
        parameters = [str(doc_id), min_confidence]
        if not include_pronouns:
            clauses.append("source_node.node_type != 'pronoun'")
            clauses.append("target_node.node_type != 'pronoun'")
        if hide_generic_relations:
            placeholders = ",".join("?" for _ in GENERIC_RELATION_KEYS)
            clauses.append(f"COALESCE(e.relation_key, '') NOT IN ({placeholders})")
            parameters.extend(sorted(GENERIC_RELATION_KEYS))
        if relation_query:
            relation_query = normalize_query(relation_query)
            clauses.append(
                "(lower(e.relation_key) LIKE ? OR lower(e.relation) LIKE ?)"
            )
            parameters.extend([like(relation_query), like(relation_query)])

        with self.connection() as connection:
            result = rows(
                connection.execute(
                    f"""
                    SELECT e.edge_id, e.source, e.target, e.relation,
                           e.relation_key, e.doc_id, e.title, e.artist,
                           e.confidence_max, e.confidence_mean,
                           e.occurrence_count, e.extraction_count,
                           e.negated, e.is_question, e.evidence, e.sentence_ids,
                           source_node.label AS subject,
                           source_node.node_type AS subject_type,
                           target_node.label AS object,
                           target_node.node_type AS object_type
                    FROM edges e
                    LEFT JOIN nodes source_node ON source_node.node_id = e.source
                    LEFT JOIN nodes target_node ON target_node.node_id = e.target
                    WHERE {' AND '.join(clauses)}
                    ORDER BY e.occurrence_count DESC,
                             e.confidence_max DESC,
                             e.relation_key
                    LIMIT ?
                    """,
                    [*parameters, limit],
                )
            )
        return [clean_triple(row) for row in result]

    def song_graph(
        self,
        doc_id,
        min_confidence=0.55,
        limit_entities=80,
        limit_triples=150,
        include_pronouns=True,
        hide_generic_relations=False,
    ):
        song = self.song(doc_id)
        if song is None:
            raise LookupError(f"Song not found: {doc_id}")
        limit_entities = clean_limit(limit_entities, default=80, maximum=300)
        limit_triples = clean_limit(limit_triples, default=150, maximum=600)
        entities = self.song_entities(
            doc_id,
            limit=limit_entities,
            include_pronouns=include_pronouns,
        )
        triples = self.song_triples(
            doc_id,
            min_confidence=min_confidence,
            limit=limit_triples,
            include_pronouns=include_pronouns,
            hide_generic_relations=hide_generic_relations,
        )
        nodes_by_id = {}
        edges = []
        song_node_id = f"song:{doc_id}"
        nodes_by_id[song_node_id] = graph_node(
            song_node_id,
            song["title"],
            "song",
            artist=song["artist"],
            doc_id=doc_id,
        )

        artist = self.song_artist_node(doc_id)
        if artist:
            nodes_by_id[artist["node_id"]] = graph_node(
                artist["node_id"],
                artist["label"],
                "artist",
            )
            edges.append(
                graph_edge(
                    f"performs:{doc_id}",
                    artist["node_id"],
                    song_node_id,
                    "performs",
                    "performs",
                    weight=1,
                )
            )

        for entity in entities:
            nodes_by_id[entity["node_id"]] = graph_node(
                entity["node_id"],
                entity["label"],
                entity["node_type"],
                mention_weight=entity.get("mention_weight"),
            )
            edges.append(
                graph_edge(
                    f"mentions:{doc_id}:{entity['node_id']}",
                    song_node_id,
                    entity["node_id"],
                    "mentions",
                    "mentions",
                    weight=entity.get("mention_weight", 1),
                )
            )

        missing_node_ids = sorted(
            {
                node_id
                for triple in triples
                for node_id in (triple["source"], triple["target"])
                if node_id not in nodes_by_id
            }
        )
        for node in self.nodes_by_ids(missing_node_ids):
            nodes_by_id[node["node_id"]] = graph_node(
                node["node_id"],
                node["label"],
                node["node_type"],
            )
        for triple in triples:
            edges.append(
                graph_edge(
                    triple["edge_id"],
                    triple["source"],
                    triple["target"],
                    "relation",
                    triple["relation"],
                    weight=triple.get("occurrence_count") or 1,
                    confidence=triple.get("confidence_mean"),
                    evidence=triple.get("evidence_preview"),
                    negated=triple.get("negated") or None,
                )
            )

        return {
            "mode": "song",
            "song": song,
            "stats": self.song_stats(doc_id),
            "graph": cytoscape_payload(nodes_by_id.values(), edges),
            "triples": triples,
            "entities": entities,
        }

    def entity_graph(
        self,
        node_id,
        min_confidence=0.55,
        limit_edges=180,
        include_song_mentions=True,
    ):
        node = self.node(node_id)
        if node is None:
            raise LookupError(f"Entity not found: {node_id}")
        limit_edges = clean_limit(limit_edges, default=180, maximum=600)
        min_confidence = clean_float(min_confidence, default=0.55, minimum=0.0)
        with self.connection() as connection:
            relation_edges = rows(
                connection.execute(
                    """
                    SELECT e.edge_id, e.source, e.target, e.relation,
                           e.relation_key, e.doc_id, e.title, e.artist,
                           e.confidence_max, e.confidence_mean,
                           e.occurrence_count, e.extraction_count,
                           e.negated, e.is_question, e.evidence, e.sentence_ids,
                           source_node.label AS subject,
                           source_node.node_type AS subject_type,
                           target_node.label AS object,
                           target_node.node_type AS object_type
                    FROM edges e
                    LEFT JOIN nodes source_node ON source_node.node_id = e.source
                    LEFT JOIN nodes target_node ON target_node.node_id = e.target
                    WHERE e.edge_type = 'relation'
                      AND (e.source = ? OR e.target = ?)
                      AND COALESCE(e.confidence_mean, 0) >= ?
                    ORDER BY e.occurrence_count DESC, e.confidence_max DESC
                    LIMIT ?
                    """,
                    (node_id, node_id, min_confidence, limit_edges),
                )
            )
            mentions = []
            if include_song_mentions:
                mentions = rows(
                    connection.execute(
                        """
                        SELECT e.edge_id, e.source, e.target, e.doc_id,
                               e.weight, song.label AS title, song.artist
                        FROM edges e
                        JOIN nodes song ON song.node_id = e.source
                        WHERE e.edge_type = 'mentions'
                          AND e.target = ?
                        ORDER BY e.weight DESC, song.label
                        LIMIT 80
                        """,
                        (node_id,),
                    )
                )

        triples = [clean_triple(row) for row in relation_edges]
        nodes_by_id = {
            node["node_id"]: graph_node(
                node["node_id"],
                node["label"],
                node["node_type"],
            )
        }
        edges = []
        missing = sorted(
            {
                value
                for triple in triples
                for value in (triple["source"], triple["target"])
                if value not in nodes_by_id
            }
        )
        for graph_node_row in self.nodes_by_ids(missing):
            nodes_by_id[graph_node_row["node_id"]] = graph_node(
                graph_node_row["node_id"],
                graph_node_row["label"],
                graph_node_row["node_type"],
            )
        for triple in triples:
            edges.append(
                graph_edge(
                    triple["edge_id"],
                    triple["source"],
                    triple["target"],
                    "relation",
                    triple["relation"],
                    weight=triple.get("occurrence_count") or 1,
                    confidence=triple.get("confidence_mean"),
                    evidence=triple.get("evidence_preview"),
                    negated=triple.get("negated") or None,
                )
            )
        for mention in mentions:
            nodes_by_id[mention["source"]] = graph_node(
                mention["source"],
                mention["title"],
                "song",
                artist=mention["artist"],
                doc_id=mention["doc_id"],
            )
            edges.append(
                graph_edge(
                    mention["edge_id"],
                    mention["source"],
                    mention["target"],
                    "mentions",
                    "mentions",
                    weight=mention["weight"],
                )
            )
        return {
            "mode": "entity",
            "entity": node,
            "graph": cytoscape_payload(nodes_by_id.values(), edges),
            "triples": triples,
            "songs": clean_records(mentions),
        }

    def relation_graph(self, relation_key, min_confidence=0.55, limit_edges=180):
        relation_key = normalize_query(relation_key)
        if not relation_key:
            raise ValueError("relation_key must be non-empty.")
        min_confidence = clean_float(min_confidence, default=0.55, minimum=0.0)
        limit_edges = clean_limit(limit_edges, default=180, maximum=600)
        with self.connection() as connection:
            relation_edges = rows(
                connection.execute(
                    """
                    SELECT e.edge_id, e.source, e.target, e.relation,
                           e.relation_key, e.doc_id, e.title, e.artist,
                           e.confidence_max, e.confidence_mean,
                           e.occurrence_count, e.extraction_count,
                           e.negated, e.is_question, e.evidence, e.sentence_ids,
                           source_node.label AS subject,
                           source_node.node_type AS subject_type,
                           target_node.label AS object,
                           target_node.node_type AS object_type
                    FROM edges e
                    LEFT JOIN nodes source_node ON source_node.node_id = e.source
                    LEFT JOIN nodes target_node ON target_node.node_id = e.target
                    WHERE e.edge_type = 'relation'
                      AND lower(e.relation_key) = ?
                      AND COALESCE(e.confidence_mean, 0) >= ?
                    ORDER BY e.occurrence_count DESC, e.confidence_max DESC
                    LIMIT ?
                    """,
                    (relation_key, min_confidence, limit_edges),
                )
            )

        triples = [clean_triple(row) for row in relation_edges]
        nodes_by_id = {}
        for node in self.nodes_by_ids(
            sorted(
                {
                    value
                    for triple in triples
                    for value in (triple["source"], triple["target"])
                }
            )
        ):
            nodes_by_id[node["node_id"]] = graph_node(
                node["node_id"],
                node["label"],
                node["node_type"],
            )
        edges = [
            graph_edge(
                triple["edge_id"],
                triple["source"],
                triple["target"],
                "relation",
                triple["relation"],
                weight=triple.get("occurrence_count") or 1,
                confidence=triple.get("confidence_mean"),
                evidence=triple.get("evidence_preview"),
                song=triple.get("title"),
                artist=triple.get("artist"),
                negated=triple.get("negated") or None,
            )
            for triple in triples
        ]
        return {
            "mode": "relation",
            "relation_key": relation_key,
            "summary": self.relation_summary(relation_key),
            "graph": cytoscape_payload(nodes_by_id.values(), edges),
            "triples": triples,
        }

    def relation_summary(self, relation_key):
        relation_key = normalize_query(relation_key)
        index = self.index_connection()
        if index is not None:
            try:
                row = index.execute(
                    """
                    SELECT relation_key, relation, triple_count, song_count,
                           artist_count, occurrence_count, confidence_mean
                    FROM relation_summary
                    WHERE lower(relation_key) = ?
                    LIMIT 1
                    """,
                    (relation_key,),
                ).fetchone()
                index.close()
                if row:
                    return clean_numbers(dict(row))
            except sqlite3.Error:
                index.close()
        with self.connection() as connection:
            row = connection.execute(
                """
                SELECT relation_key,
                       relation_key AS relation,
                       COUNT(*) AS triple_count,
                       COUNT(DISTINCT doc_id) AS song_count,
                       COUNT(DISTINCT artist) AS artist_count,
                       COALESCE(SUM(occurrence_count), 0) AS occurrence_count,
                       AVG(confidence_mean) AS confidence_mean
                FROM edges
                WHERE edge_type = 'relation'
                  AND lower(relation_key) = ?
                GROUP BY relation_key
                LIMIT 1
                """,
                (relation_key,),
            ).fetchone()
        return clean_numbers(dict(row)) if row else None

    def song_artist_node(self, doc_id):
        with self.connection() as connection:
            row = connection.execute(
                """
                SELECT n.node_id, n.label, n.node_type
                FROM edges e
                JOIN nodes n ON n.node_id = e.source
                WHERE e.edge_type = 'performs'
                  AND e.target = ?
                LIMIT 1
                """,
                (f"song:{doc_id}",),
            ).fetchone()
            return dict(row) if row else None

    def node(self, node_id):
        with self.connection() as connection:
            row = connection.execute(
                """
                SELECT node_id, label, node_type, doc_id, artist
                FROM nodes
                WHERE node_id = ?
                LIMIT 1
                """,
                (str(node_id),),
            ).fetchone()
            return clean_numbers(dict(row)) if row else None

    def nodes_by_ids(self, node_ids):
        node_ids = [node_id for node_id in node_ids if node_id]
        if not node_ids:
            return []
        result = []
        with self.connection() as connection:
            for chunk in chunks(node_ids, 500):
                placeholders = ",".join("?" for _ in chunk)
                result.extend(
                    rows(
                        connection.execute(
                            f"""
                            SELECT node_id, label, node_type, doc_id, artist
                            FROM nodes
                            WHERE node_id IN ({placeholders})
                            """,
                            chunk,
                        )
                    )
                )
        return clean_records(result)


def build_local_index(
    graph_dir=DEFAULT_GRAPH_DIR,
    output_database=DEFAULT_INDEX_DATABASE,
    overwrite=False,
):
    """Build compact summary tables that make the local explorer feel snappy."""
    graph_dir = Path(graph_dir)
    source_database = graph_dir / "narrative_graph.sqlite"
    output_database = Path(output_database)
    if not source_database.exists():
        raise FileNotFoundError(f"OpenIE graph database does not exist: {source_database}")
    if output_database.exists() and not overwrite:
        raise FileExistsError(
            f"Index already exists: {output_database}. Use overwrite=True to rebuild."
        )
    output_database.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_database.with_suffix(output_database.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()

    start = time.time()
    connection = sqlite3.connect(temporary)
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=NORMAL")
        connection.execute("PRAGMA temp_store=FILE")
        connection.execute("ATTACH DATABASE ? AS source", (str(source_database),))
        connection.executescript(
            """
            CREATE TABLE song_summary AS
            WITH relation_stats AS (
              SELECT doc_id,
                     COUNT(*) AS accepted_triples,
                     COUNT(DISTINCT relation_key) AS relation_keys,
                     COALESCE(SUM(occurrence_count), 0) AS evidence_occurrences,
                     AVG(confidence_mean) AS confidence_mean
              FROM source.edges
              WHERE edge_type = 'relation'
              GROUP BY doc_id
            ),
            mention_stats AS (
              SELECT doc_id,
                     COUNT(*) AS mentioned_entities,
                     COALESCE(SUM(weight), 0) AS mention_weight
              FROM source.edges
              WHERE edge_type = 'mentions'
              GROUP BY doc_id
            )
            SELECT n.doc_id,
                   n.label AS title,
                   n.artist,
                   COALESCE(r.accepted_triples, 0) AS accepted_triples,
                   COALESCE(r.relation_keys, 0) AS relation_keys,
                   COALESCE(r.evidence_occurrences, 0) AS evidence_occurrences,
                   r.confidence_mean,
                   COALESCE(m.mentioned_entities, 0) AS mentioned_entities,
                   COALESCE(m.mention_weight, 0) AS mention_weight
            FROM source.nodes n
            LEFT JOIN relation_stats r ON r.doc_id = n.doc_id
            LEFT JOIN mention_stats m ON m.doc_id = n.doc_id
            WHERE n.node_type = 'song';

            CREATE TABLE entity_summary AS
            WITH mention_stats AS (
              SELECT target AS node_id,
                     COUNT(DISTINCT doc_id) AS song_count,
                     COALESCE(SUM(weight), 0) AS mention_weight
              FROM source.edges
              WHERE edge_type = 'mentions'
              GROUP BY target
            ),
            out_stats AS (
              SELECT source AS node_id,
                     COUNT(*) AS out_relations,
                     COALESCE(SUM(occurrence_count), 0) AS out_occurrences
              FROM source.edges
              WHERE edge_type = 'relation'
              GROUP BY source
            ),
            in_stats AS (
              SELECT target AS node_id,
                     COUNT(*) AS in_relations,
                     COALESCE(SUM(occurrence_count), 0) AS in_occurrences
              FROM source.edges
              WHERE edge_type = 'relation'
              GROUP BY target
            )
            SELECT n.node_id,
                   n.label,
                   n.node_type,
                   COALESCE(m.song_count, 0) AS song_count,
                   COALESCE(m.mention_weight, 0) AS mention_weight,
                   COALESCE(o.out_relations, 0) AS out_relations,
                   COALESCE(i.in_relations, 0) AS in_relations,
                   COALESCE(o.out_relations, 0) + COALESCE(i.in_relations, 0)
                     AS relation_degree,
                   COALESCE(o.out_occurrences, 0) + COALESCE(i.in_occurrences, 0)
                     AS relation_occurrences
            FROM source.nodes n
            LEFT JOIN mention_stats m ON m.node_id = n.node_id
            LEFT JOIN out_stats o ON o.node_id = n.node_id
            LEFT JOIN in_stats i ON i.node_id = n.node_id
            WHERE n.node_type IN ('entity', 'narrator', 'addressee', 'pronoun');

            CREATE TABLE relation_summary AS
            SELECT relation_key,
                   relation_key AS relation,
                   COUNT(*) AS triple_count,
                   COUNT(DISTINCT doc_id) AS song_count,
                   COUNT(DISTINCT artist) AS artist_count,
                   COALESCE(SUM(occurrence_count), 0) AS occurrence_count,
                   AVG(confidence_mean) AS confidence_mean,
                   MAX(confidence_max) AS confidence_max,
                   SUM(CASE WHEN negated THEN 1 ELSE 0 END) AS negated_triples
            FROM source.edges
            WHERE edge_type = 'relation'
            GROUP BY relation_key;

            CREATE TABLE confidence_histogram AS
            SELECT ROUND(confidence_mean * 20) / 20 AS bin,
                   COUNT(*) AS count
            FROM source.edges
            WHERE edge_type = 'relation'
              AND confidence_mean IS NOT NULL
            GROUP BY bin;

            CREATE INDEX idx_song_title ON song_summary(title);
            CREATE INDEX idx_song_artist ON song_summary(artist);
            CREATE INDEX idx_song_doc_id ON song_summary(doc_id);
            CREATE INDEX idx_entity_label ON entity_summary(label);
            CREATE INDEX idx_entity_type ON entity_summary(node_type);
            CREATE INDEX idx_entity_weight ON entity_summary(mention_weight);
            CREATE INDEX idx_relation_key ON relation_summary(relation_key);
            CREATE INDEX idx_relation_count ON relation_summary(occurrence_count);
            CREATE INDEX idx_confidence_bin ON confidence_histogram(bin);
            """
        )
        counts = {}
        for table in [
            "song_summary",
            "entity_summary",
            "relation_summary",
            "confidence_histogram",
        ]:
            counts[table] = int(
                connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            )
        connection.commit()
    finally:
        connection.close()

    if output_database.exists():
        output_database.unlink()
    temporary.replace(output_database)
    manifest_path = output_database.with_name("index_manifest.json")
    manifest = {
        "source_database": str(source_database),
        "output_database": str(output_database),
        "elapsed_seconds": round(time.time() - start, 3),
        "counts": counts,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"database": output_database, "manifest": manifest_path, "counts": counts}


def read_json(path):
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_query(value):
    return " ".join(str(value or "").strip().lower().split())


def like(value):
    return f"%{value}%"


def clean_limit(value, default=25, maximum=100):
    try:
        value = int(value)
    except (TypeError, ValueError):
        value = default
    return max(1, min(value, maximum))


def clean_float(value, default=0.0, minimum=None, maximum=None):
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = default
    if minimum is not None:
        value = max(value, minimum)
    if maximum is not None:
        value = min(value, maximum)
    return value


def rows(cursor):
    return [clean_numbers(dict(row)) for row in cursor.fetchall()]


def clean_records(records):
    return [clean_numbers(record) for record in records]


def clean_numbers(record):
    cleaned = {}
    for key, value in record.items():
        if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
            cleaned[key] = None
        else:
            cleaned[key] = value
    return cleaned


def split_evidence(value, limit=3):
    if not value:
        return []
    parts = [part.strip() for part in str(value).split(" || ") if part.strip()]
    return parts[:limit]


def clean_triple(row):
    record = clean_numbers(dict(row))
    evidence = split_evidence(record.get("evidence"), limit=5)
    record["evidence_list"] = evidence
    record["evidence_preview"] = evidence[0] if evidence else ""
    record["negated"] = bool(record.get("negated"))
    record["is_question"] = bool(record.get("is_question"))
    return record


def graph_node(node_id, label, node_type, **extra):
    data = {
        "id": str(node_id),
        "label": str(label or node_id),
        "node_type": str(node_type or "node"),
    }
    data.update({key: value for key, value in extra.items() if value is not None})
    return {"data": clean_numbers(data)}


def graph_edge(edge_id, source, target, edge_type, label, **extra):
    data = {
        "id": str(edge_id),
        "source": str(source),
        "target": str(target),
        "edge_type": str(edge_type or "edge"),
        "label": str(label or edge_type or ""),
    }
    data.update({key: value for key, value in extra.items() if value is not None})
    return {"data": clean_numbers(data)}


def cytoscape_payload(nodes, edges):
    nodes = list(nodes)
    edges = list(edges)
    return {
        "nodes": nodes,
        "edges": edges,
        "node_count": len(nodes),
        "edge_count": len(edges),
    }


def chunks(values, size):
    for index in range(0, len(values), size):
        yield values[index : index + size]
