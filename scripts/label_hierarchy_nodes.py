#!/usr/bin/env python3
"""Build evidence and optionally generate titles/descriptions for hierarchy nodes."""


import argparse
import os
from pathlib import Path

import pandas as pd

from src.hierarchy_labeling import (
    LEVEL_ORDER,
    HierarchyLabelingConfig,
    OpenAILabelingConfig,
    build_hierarchy_labeling_evidence,
    default_hierarchy_paths,
    generate_labels,
    load_hierarchy_labeling_artifacts,
    save_evidence_artifacts,
    save_prompt_previews,
    select_evidence,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hierarchy-dir",
        default="outputs/hierarchical_communities",
        help="Directory containing hierarchy parquet/json artifacts.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/hierarchical_communities/labeling",
        help="Where evidence, prompts, raw responses, and generated labels are saved.",
    )
    parser.add_argument(
        "--levels",
        nargs="+",
        choices=LEVEL_ORDER,
        help="Optional subset of levels to label.",
    )
    parser.add_argument(
        "--node-id",
        nargs="+",
        help="Optional specific node ids such as R001 C034 N0057.",
    )
    parser.add_argument("--top-terms", type=int, default=12)
    parser.add_argument("--top-nmf-topics", type=int, default=5)
    parser.add_argument("--representative-songs", type=int, default=8)
    parser.add_argument("--boundary-songs", type=int, default=6)
    parser.add_argument("--top-artists", type=int, default=10)
    parser.add_argument("--top-children", type=int, default=12)
    parser.add_argument("--sibling-context", type=int, default=10)
    parser.add_argument(
        "--preview-prompts",
        type=int,
        default=3,
        help="Write this many prompt previews. Use 0 to skip.",
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Call the OpenAI API. Without this, the script only builds evidence/previews.",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OPENAI_MODEL", "gpt-4o"),
        help="OpenAI model to use when --generate is enabled.",
    )
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=900)
    parser.add_argument(
        "--token-parameter",
        choices=("auto", "max_tokens", "max_completion_tokens"),
        default="auto",
        help=(
            "Token-budget parameter for Chat Completions. Use auto for GPT-5/o-series "
            "compatibility."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY")
    parser.add_argument(
        "--no-json-response-format",
        action="store_true",
        help="Disable OpenAI JSON response_format for models that do not support it.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Regenerate labels even if hierarchy_node_descriptions.jsonl exists.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    hierarchy_dir = Path(args.hierarchy_dir)
    output_dir = Path(args.output_dir)
    labeling_config = HierarchyLabelingConfig(
        top_terms=args.top_terms,
        top_nmf_topics=args.top_nmf_topics,
        representative_songs=args.representative_songs,
        boundary_songs=args.boundary_songs,
        top_artists=args.top_artists,
        top_children=args.top_children,
        sibling_context=args.sibling_context,
    )

    print(f"Loading hierarchy artifacts from {hierarchy_dir}")
    artifacts = load_hierarchy_labeling_artifacts(hierarchy_dir)
    evidence = build_hierarchy_labeling_evidence(artifacts, labeling_config)
    selected = select_evidence(evidence, levels=args.levels, node_ids=args.node_id)
    paths = save_evidence_artifacts(
        output_dir,
        evidence=evidence,
        config=labeling_config,
        source_paths=default_hierarchy_paths(hierarchy_dir),
    )
    print(f"Evidence nodes: {len(evidence):,}")
    print(f"Selected nodes: {len(selected):,}")
    for level in LEVEL_ORDER:
        count = sum(1 for item in selected if item["level"] == level)
        if count:
            print(f"  {level}: {count:,}")
    print(f"Saved evidence: {paths['evidence']}")
    print(f"Saved manifest: {paths['manifest']}")

    if args.preview_prompts:
        preview_paths = save_prompt_previews(
            output_dir,
            evidence=selected,
            count=min(args.preview_prompts, len(selected)),
            config=labeling_config,
        )
        print("Prompt previews:")
        for path in preview_paths:
            print(f"  {path}")

    if not args.generate:
        print("\nDry run complete. Add --generate to call the OpenAI API.")
        return

    openai_config = OpenAILabelingConfig(
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        token_parameter=args.token_parameter,
        api_key_env=args.api_key_env,
        use_json_response_format=not args.no_json_response_format,
    )
    print(f"\nGenerating labels with model: {openai_config.model}")
    print(f"API key environment variable: {openai_config.api_key_env}")
    labels = generate_labels(
        selected,
        output_dir=output_dir,
        openai_config=openai_config,
        labeling_config=labeling_config,
        levels=args.levels,
        node_ids=args.node_id,
        batch_size=args.batch_size,
        resume=not args.no_resume,
    )
    print(f"Generated/loaded labels: {len(labels):,}")
    label_frame = pd.DataFrame(labels)
    if not label_frame.empty:
        print(
            label_frame[["node_id", "title", "confidence"]]
            .head(20)
            .to_string(index=False)
        )
    print(f"Saved labels under: {output_dir}")


if __name__ == "__main__":
    main()
