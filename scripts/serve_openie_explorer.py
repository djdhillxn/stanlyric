#!/usr/bin/env python3
"""Serve the local StanLyric OpenIE narrative graph explorer."""

import argparse
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from src.openie_explorer import (
    DEFAULT_GRAPH_DIR,
    DEFAULT_INDEX_DATABASE,
    OpenIEExplorer,
    clean_float,
    clean_limit,
)


APP_DIR = Path(__file__).resolve().parents[1] / "apps" / "openie_explorer"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-dir", default=str(DEFAULT_GRAPH_DIR))
    parser.add_argument("--index-database", default=str(DEFAULT_INDEX_DATABASE))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7861)
    parser.add_argument("--debug", action="store_true")
    return parser.parse_args()


def create_app(graph_dir=DEFAULT_GRAPH_DIR, index_database=DEFAULT_INDEX_DATABASE):
    explorer = OpenIEExplorer(graph_dir=graph_dir, index_database=index_database)
    app = Flask(
        __name__,
        static_folder=str(APP_DIR),
        static_url_path="/static",
    )
    app.config["JSON_SORT_KEYS"] = False

    @app.get("/")
    def index():
        return send_from_directory(APP_DIR, "index.html")

    @app.get("/api/overview")
    def overview():
        return jsonify(explorer.overview(top_n=request_limit("top_n", 20, 100)))

    @app.get("/api/search/songs")
    def search_songs():
        return jsonify(
            {
                "results": explorer.search_songs(
                    request.args.get("q", ""),
                    limit=request_limit("limit", 25, 100),
                )
            }
        )

    @app.get("/api/search/entities")
    def search_entities():
        return jsonify(
            {
                "results": explorer.search_entities(
                    request.args.get("q", ""),
                    limit=request_limit("limit", 25, 100),
                    include_pronouns=request_bool("include_pronouns", False),
                )
            }
        )

    @app.get("/api/search/relations")
    def search_relations():
        return jsonify(
            {
                "results": explorer.search_relations(
                    request.args.get("q", ""),
                    limit=request_limit("limit", 25, 100),
                )
            }
        )

    @app.get("/api/song/<doc_id>")
    def song_detail(doc_id):
        return jsonify(
            explorer.song_detail(
                doc_id,
                min_confidence=request_float("min_confidence", 0.55, 0.0, 1.0),
                limit_triples=request_limit("limit_triples", 75, 500),
                include_pronouns=request_bool("include_pronouns", True),
                hide_generic_relations=request_bool("hide_generic_relations", False),
            )
        )

    @app.get("/api/song/<doc_id>/graph")
    def song_graph(doc_id):
        return jsonify(
            explorer.song_graph(
                doc_id,
                min_confidence=request_float("min_confidence", 0.55, 0.0, 1.0),
                limit_entities=request_limit("limit_entities", 80, 300),
                limit_triples=request_limit("limit_triples", 150, 600),
                include_pronouns=request_bool("include_pronouns", True),
                hide_generic_relations=request_bool("hide_generic_relations", False),
            )
        )

    @app.get("/api/entity/graph")
    def entity_graph():
        return jsonify(
            explorer.entity_graph(
                request.args.get("node_id", ""),
                min_confidence=request_float("min_confidence", 0.55, 0.0, 1.0),
                limit_edges=request_limit("limit_edges", 180, 600),
                include_song_mentions=request_bool("include_song_mentions", True),
            )
        )

    @app.get("/api/relation/graph")
    def relation_graph():
        return jsonify(
            explorer.relation_graph(
                request.args.get("relation_key", ""),
                min_confidence=request_float("min_confidence", 0.55, 0.0, 1.0),
                limit_edges=request_limit("limit_edges", 180, 600),
            )
        )

    @app.errorhandler(LookupError)
    def handle_lookup(error):
        return jsonify({"error": str(error)}), 404

    @app.errorhandler(Exception)
    def handle_error(error):
        return jsonify({"error": str(error)}), 500

    return app


def request_limit(name, default, maximum):
    return clean_limit(request.args.get(name), default=default, maximum=maximum)


def request_float(name, default, minimum=None, maximum=None):
    return clean_float(
        request.args.get(name),
        default=default,
        minimum=minimum,
        maximum=maximum,
    )


def request_bool(name, default=False):
    value = request.args.get(name)
    if value is None:
        return default
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def main():
    args = parse_args()
    app = create_app(
        graph_dir=args.graph_dir,
        index_database=args.index_database,
    )
    url = f"http://{args.host}:{args.port}"
    print(f"StanLyric OpenIE explorer: {url}")
    print(f"Graph artifacts: {args.graph_dir}")
    print(f"Index database: {args.index_database}")
    app.run(
        host=args.host,
        port=args.port,
        debug=args.debug,
        use_reloader=False,
    )


if __name__ == "__main__":
    main()
