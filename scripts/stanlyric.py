"""One human-friendly command router for the StanLyric pipeline scripts."""

import runpy
import sys

COMMAND_GROUPS = {
    "data": {
        "download": "scripts.download_data",
        "discover-hf-files": "scripts.discover_hf_files",
        "prepare-corpus": "scripts.prepare_corpus",
    },
    "bm25": {
        "build-index": "scripts.build_index",
        "search": "scripts.search",
        "evaluate": "scripts.evaluate",
        "export-web": "scripts.export_stanlyric_web",
        "estimate-web-index-size": "scripts.estimate_web_index_size",
    },
    "topics": {
        "train-nmf": "scripts.train_nmf_topics",
    },
    "embeddings": {
        "embed-cohere": "scripts.embed_songs_cohere",
        "build-communities": "scripts.build_embedding_communities",
        "build-atlas": "scripts.build_embedding_atlas",
        "analyze-communities": "scripts.analyze_embedding_communities",
        "build-hierarchy": "scripts.build_hierarchical_communities",
        "label-hierarchy": "scripts.label_hierarchy_nodes",
        "export-hierarchy-labels": "scripts.export_hierarchy_labels",
    },
    "openie": {
        "setup-stanford-openie": "scripts.setup_stanford_openie",
        "build-narrative-graph": "scripts.build_narrative_graph",
        "build-full-narrative-graph": "scripts.build_full_narrative_graph",
        "build-openie-explorer-index": "scripts.build_openie_explorer_index",
        "serve-openie-explorer": "scripts.serve_openie_explorer",
    },
}


COMMANDS = {
    command: module
    for group_commands in COMMAND_GROUPS.values()
    for command, module in group_commands.items()
}


def main():
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help", "help"}:
        print_help()
        raise SystemExit(0)

    command = sys.argv[1]
    module = COMMANDS.get(command)
    if module is None:
        print(f"Unknown StanLyric command: {command}", file=sys.stderr)
        print(file=sys.stderr)
        print_help(stream=sys.stderr)
        raise SystemExit(2)

    sys.argv = [f"python -m {module}", *sys.argv[2:]]
    runpy.run_module(module, run_name="__main__")


def print_help(stream=None):
    stream = stream or sys.stdout
    print("Usage: python -m scripts.stanlyric <command> [command options]", file=stream)
    print(file=stream)
    print("Commands:", file=stream)
    for group, commands in COMMAND_GROUPS.items():
        print(f"  {group}", file=stream)
        for command in sorted(commands):
            print(f"    {command}", file=stream)


if __name__ == "__main__":
    main()
