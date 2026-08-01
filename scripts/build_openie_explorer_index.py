#!/usr/bin/env python3
"""Build local summary indexes for the OpenIE narrative graph explorer."""

import argparse
import json

from src.openie_explorer import (
    DEFAULT_GRAPH_DIR,
    DEFAULT_INDEX_DATABASE,
    build_local_index,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-dir", default=str(DEFAULT_GRAPH_DIR))
    parser.add_argument("--output-database", default=str(DEFAULT_INDEX_DATABASE))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    paths = build_local_index(
        graph_dir=args.graph_dir,
        output_database=args.output_database,
        overwrite=args.overwrite,
    )
    print("OpenIE explorer index built.")
    print(
        json.dumps(
            {
                "database": str(paths["database"]),
                "manifest": str(paths["manifest"]),
                "counts": paths["counts"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
