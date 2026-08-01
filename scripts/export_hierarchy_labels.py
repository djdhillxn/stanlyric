#!/usr/bin/env python3
"""Merge generated hierarchy labels into the compact portfolio hierarchy JSON."""


import argparse
import shutil
from pathlib import Path

from src.hierarchy_labeling import save_labeled_hierarchy_payload


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hierarchy-json",
        default="outputs/hierarchical_communities/stanlyric_hierarchy.json",
        help="Base compact hierarchy payload.",
    )
    parser.add_argument(
        "--labels",
        default="outputs/hierarchical_communities/labeling/hierarchy_node_descriptions.jsonl",
        help="Generated hierarchy label records as JSONL or JSON.",
    )
    parser.add_argument(
        "--output",
        default="outputs/hierarchical_communities/labeling/stanlyric_hierarchy_labeled.json",
        help="Local labeled hierarchy payload to write.",
    )
    parser.add_argument(
        "--portfolio-output",
        help="Optional GitHub.io destination, usually assets/json/stanlyric/stanlyric_hierarchy.json.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output = save_labeled_hierarchy_payload(
        hierarchy_json_path=args.hierarchy_json,
        labels_path=args.labels,
        output_path=args.output,
    )
    print(f"Saved labeled hierarchy: {output}")
    print(f"Size: {output.stat().st_size / 1024 / 1024:.2f} MiB")
    if args.portfolio_output:
        destination = Path(args.portfolio_output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(output, destination)
        print(f"Copied portfolio hierarchy: {destination}")


if __name__ == "__main__":
    main()
