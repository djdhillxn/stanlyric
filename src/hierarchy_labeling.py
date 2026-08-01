"""LLM-assisted titles and descriptions for hierarchy nodes.

This module keeps the labeling workflow evidence-first: every generated title
and description is derived from saved hierarchy artifacts rather than from raw
lyrics or opaque embedding vectors.
"""


import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.records import SimpleRecord, asdict

LABELING_SCHEMA_VERSION = 1
PROMPT_VERSION = "stanlyric_hierarchy_labeling_v1"
LEVEL_ORDER = ("region", "community", "neighborhood")
CONFIDENCE_VALUES = {"high", "medium", "low"}


class HierarchyLabelingConfig(SimpleRecord):
    """Controls the evidence included in hierarchy-labeling prompts."""

    _fields = (
        "top_terms",
        "top_nmf_topics",
        "representative_songs",
        "boundary_songs",
        "top_artists",
        "top_children",
        "sibling_context",
        "evidence_char_budget",
        "title_min_words",
        "title_max_words",
        "description_min_sentences",
        "description_max_sentences",
    )
    _defaults = {
        "top_terms": 12,
        "top_nmf_topics": 5,
        "representative_songs": 8,
        "boundary_songs": 6,
        "top_artists": 10,
        "top_children": 12,
        "sibling_context": 10,
        "evidence_char_budget": 14_000,
        "title_min_words": 2,
        "title_max_words": 8,
        "description_min_sentences": 2,
        "description_max_sentences": 4,
    }


class OpenAILabelingConfig(SimpleRecord):
    """Controls OpenAI generation without storing secrets in code."""

    _fields = (
        "model",
        "temperature",
        "max_tokens",
        "token_parameter",
        "api_key_env",
        "use_json_response_format",
    )
    _defaults = {
        "model": "gpt-4o",
        "temperature": 0.2,
        "max_tokens": 900,
        "token_parameter": "auto",
        "api_key_env": "OPENAI_API_KEY",
        "use_json_response_format": True,
    }


def utc_now_iso():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def default_hierarchy_paths(hierarchy_dir):
    """Return the standard hierarchy artifact paths."""
    hierarchy_dir = Path(hierarchy_dir)
    return {
        "nodes": hierarchy_dir / "hierarchy_nodes.parquet",
        "metrics": hierarchy_dir / "hierarchy_node_metrics.parquet",
        "terms": hierarchy_dir / "hierarchy_terms.parquet",
        "nmf_topics": hierarchy_dir / "hierarchy_nmf_topics.parquet",
        "representatives": hierarchy_dir / "hierarchy_representative_songs.parquet",
        "boundaries": hierarchy_dir / "hierarchy_boundary_songs.parquet",
        "membership": hierarchy_dir / "hierarchical_song_membership.parquet",
        "edges": hierarchy_dir / "hierarchy_edges.parquet",
        "summary": hierarchy_dir / "hierarchy_summary.json",
    }


def load_hierarchy_labeling_artifacts(
    hierarchy_dir,
):
    """Load saved hierarchy artifacts required for label evidence."""
    paths = default_hierarchy_paths(hierarchy_dir)
    missing = [name for name, path in paths.items() if not path.exists()]
    if missing:
        missing_paths = ", ".join(str(paths[name]) for name in missing)
        raise FileNotFoundError(f"Missing hierarchy labeling inputs: {missing_paths}")

    artifacts = {}
    for name, path in paths.items():
        if path.suffix == ".parquet":
            artifacts[name] = pd.read_parquet(path)
        elif path.suffix == ".json":
            with path.open("r", encoding="utf-8") as f:
                artifacts[name] = json.load(f)
        else:
            raise ValueError(f"Unsupported hierarchy artifact: {path}")
    return artifacts


def build_hierarchy_labeling_evidence(
    artifacts,
    config=None,
):
    """Build one compact, auditable evidence packet for every hierarchy node."""
    config = config or HierarchyLabelingConfig()
    nodes = _as_frame(artifacts["nodes"])
    terms = _as_frame(artifacts["terms"])
    nmf_topics = _as_frame(artifacts["nmf_topics"])
    representatives = _as_frame(artifacts["representatives"])
    boundaries = _as_frame(artifacts["boundaries"])
    membership = _as_frame(artifacts["membership"])
    edges = _as_frame(artifacts["edges"])
    summary = dict(artifacts["summary"])

    nodes = nodes.sort_values(["level", "level_rank"], key=_level_sort_key).reset_index(
        drop=True
    )
    node_by_id = {
        str(row.node_id): row._asdict() for row in nodes.itertuples(index=False)
    }
    children_by_parent = _children_by_parent(edges)
    siblings_by_parent = _siblings_by_parent(nodes)
    top_artists = _top_artists_by_node(membership, config)

    evidence = []
    for row in nodes.itertuples(index=False):
        node = row._asdict()
        level = str(node["level"])
        level_id = int(node["level_id"])
        node_id = str(node["node_id"])
        parent_id = _none_if_missing(node.get("parent_node_id"))
        child_ids = children_by_parent.get(node_id, [])
        sibling_ids = [
            sibling_id
            for sibling_id in siblings_by_parent.get(parent_id, [])
            if sibling_id != node_id
        ]

        evidence.append(
            {
                "schema_version": LABELING_SCHEMA_VERSION,
                "prompt_version": PROMPT_VERSION,
                "node_id": node_id,
                "level": level,
                "level_id": level_id,
                "rank": int(node["level_rank"]),
                "parent_node_id": parent_id,
                "size": int(node["size"]),
                "current_term_label": _safe_str(node.get("term_label")),
                "terminal": bool(node.get("is_terminal", False)),
                "metrics": _node_metrics(node),
                "top_terms": _term_records(terms, level, level_id, config.top_terms),
                "nmf_topics": _topic_records(
                    nmf_topics,
                    level,
                    level_id,
                    config.top_nmf_topics,
                ),
                "representative_songs": _song_records(
                    representatives,
                    level,
                    level_id,
                    "representative_rank",
                    config.representative_songs,
                    extra_fields=("centroid_similarity",),
                ),
                "boundary_songs": _song_records(
                    boundaries,
                    level,
                    level_id,
                    "boundary_rank",
                    config.boundary_songs,
                    extra_fields=(
                        "external_strength_ratio",
                        "external_edge_count",
                        "neighbor_community_count",
                    ),
                ),
                "top_artists": top_artists.get(node_id, []),
                "parent_snapshot": (
                    None if parent_id is None else _node_snapshot(node_by_id[parent_id])
                ),
                "child_snapshots": [
                    _node_snapshot(node_by_id[child_id])
                    for child_id in child_ids[: config.top_children]
                ],
                "sibling_snapshots": [
                    _node_snapshot(node_by_id[sibling_id])
                    for sibling_id in sibling_ids[: config.sibling_context]
                ],
                "corpus_summary": {
                    "songs": int(summary.get("songs", 0)),
                    "regions": int(summary.get("regions", 0)),
                    "communities": int(summary.get("communities", 0)),
                    "neighborhoods": int(summary.get("neighborhoods", 0)),
                    "strict_nesting": bool(summary.get("strict_nesting", True)),
                },
            }
        )
    return sorted(evidence, key=evidence_sort_key)


def evidence_sort_key(evidence):
    """Sort evidence top-down by hierarchy level and rank."""
    return (LEVEL_ORDER.index(str(evidence["level"])), int(evidence["rank"]))


def build_label_prompt(
    evidence_batch,
    *,
    known_labels=None,
    config=None,
):
    """Build a strict JSON prompt for one or more hierarchy nodes."""
    if not evidence_batch:
        raise ValueError("evidence_batch must contain at least one node.")
    config = config or HierarchyLabelingConfig()
    known_labels = known_labels or {}
    enriched = [
        _evidence_for_prompt(evidence, known_labels=known_labels, config=config)
        for evidence in evidence_batch
    ]
    payload = {"nodes": enriched}
    compact_payload = json.dumps(payload, ensure_ascii=False, indent=2)
    if len(compact_payload) > config.evidence_char_budget * max(len(evidence_batch), 1):
        compact_payload = _compact_json(payload)

    return (
        "You are labeling semantic clusters from a lyric embedding hierarchy for a "
        "portfolio project. Use only the evidence provided. Do not quote lyrics. "
        "Do not claim a genre, era, or cultural category unless the evidence supports it. "
        "Some evidence terms may be explicit because they come from song lyrics; avoid "
        "gratuitous profanity in the title unless it is the only honest way to identify "
        "the node.\n\n"
        "Return valid JSON only, using this exact top-level shape:\n"
        '{"labels":[{"node_id":"R001","title":"2 to 8 words",'
        '"one_line_summary":"one sentence under 35 words",'
        '"description":"2 to 4 concise sentences",'
        '"confidence":"high|medium|low","evidence_used":["term or song"]}]}\n\n'
        "Write titles that are elegant, specific, and distinct from sibling nodes. "
        "Regions should sound broad, Communities more specific, and Neighborhoods "
        "more fine-grained. Mention uncertainty inside the description when the evidence "
        "is artist-dominated or narrow.\n\n"
        f"Evidence:\n{compact_payload}"
    )


def system_prompt():
    """Return the stable system message for hierarchy labeling."""
    return (
        "You write concise, evidence-grounded labels for music lyric clusters. "
        "You return strict JSON and never invent facts beyond the supplied evidence."
    )


def parse_label_response(
    response_text,
    *,
    expected_node_ids,
):
    """Parse and validate a JSON response from the label generator."""
    expected = [str(node_id) for node_id in expected_node_ids]
    try:
        payload = json.loads(response_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Label response is not valid JSON: {exc}") from exc

    if isinstance(payload, dict) and "labels" in payload:
        labels = payload["labels"]
    elif isinstance(payload, dict) and "node_id" in payload:
        labels = [payload]
    else:
        raise ValueError('Label response must contain a "labels" array.')
    if not isinstance(labels, list):
        raise ValueError('"labels" must be a list.')

    cleaned = [validate_label_record(record) for record in labels]
    seen = [record["node_id"] for record in cleaned]
    missing = sorted(set(expected) - set(seen))
    unexpected = sorted(set(seen) - set(expected))
    if missing or unexpected:
        raise ValueError(
            "Label response node mismatch. "
            f"Missing: {missing or 'none'}; unexpected: {unexpected or 'none'}."
        )
    return sorted(cleaned, key=lambda record: expected.index(record["node_id"]))


def validate_label_record(record):
    """Normalize and validate one generated label record."""
    required = {
        "node_id",
        "title",
        "one_line_summary",
        "description",
        "confidence",
        "evidence_used",
    }
    missing = required - set(record)
    if missing:
        raise ValueError("Label record missing fields: " + ", ".join(sorted(missing)))

    node_id = _safe_str(record["node_id"])
    title = _collapse_space(record["title"])
    one_line = _collapse_space(record["one_line_summary"])
    description = _collapse_space(record["description"])
    confidence = _safe_str(record["confidence"]).lower()
    if confidence not in CONFIDENCE_VALUES:
        raise ValueError(
            f"{node_id}: confidence must be one of {sorted(CONFIDENCE_VALUES)}"
        )
    if not title:
        raise ValueError(f"{node_id}: title is empty.")
    if _word_count(title) > 12:
        raise ValueError(f"{node_id}: title is too long: {title!r}")
    if not one_line:
        raise ValueError(f"{node_id}: one_line_summary is empty.")
    if not description:
        raise ValueError(f"{node_id}: description is empty.")

    evidence_used = record["evidence_used"]
    if isinstance(evidence_used, str):
        evidence_used = [evidence_used]
    if not isinstance(evidence_used, list):
        raise ValueError(f"{node_id}: evidence_used must be a list.")
    evidence_used = [
        _collapse_space(value) for value in evidence_used if _collapse_space(value)
    ]

    return {
        "node_id": node_id,
        "title": title,
        "one_line_summary": one_line,
        "description": description,
        "confidence": confidence,
        "evidence_used": evidence_used[:8],
    }


class OpenAIHierarchyLabeler:
    """Thin OpenAI client wrapper used only when generation is requested."""

    def __init__(self, config=None):
        self.config = config or OpenAILabelingConfig()
        api_key = os.environ.get(self.config.api_key_env)
        if not api_key:
            raise RuntimeError(
                f"{self.config.api_key_env} is not set. Export it before using --generate."
            )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "OpenAI labeling requires the `openai` Python package. "
                "Install project requirements or run `python -m pip install openai`."
            ) from exc
        self.client = OpenAI(api_key=api_key)

    def generate(self, prompt):
        """Generate one strict JSON response and return response text plus usage."""
        kwargs = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt()},
                {"role": "user", "content": prompt},
            ],
            "temperature": self.config.temperature,
        }
        kwargs[
            preferred_chat_token_parameter(
                self.config.model,
                configured=self.config.token_parameter,
            )
        ] = self.config.max_tokens
        if self.config.use_json_response_format:
            kwargs["response_format"] = {"type": "json_object"}

        completion = self._create_with_compat_retries(kwargs)
        content = completion.choices[0].message.content or ""
        usage = {}
        if getattr(completion, "usage", None) is not None:
            usage_obj = completion.usage
            usage = (
                usage_obj.model_dump()
                if hasattr(usage_obj, "model_dump")
                else dict(usage_obj)
            )
        return content, usage

    def _create_with_compat_retries(self, kwargs):
        """Retry once-per-parameter when OpenAI rejects newer/older chat kwargs."""
        seen = set()
        for _ in range(5):
            fingerprint = json.dumps(
                {key: value for key, value in kwargs.items() if key != "messages"},
                sort_keys=True,
                default=str,
            )
            if fingerprint in seen:
                break
            seen.add(fingerprint)
            try:
                return self.client.chat.completions.create(**kwargs)
            except Exception as exc:
                reason = adjust_chat_kwargs_for_bad_request(kwargs, exc)
                if not reason:
                    raise
                print(f"OpenAI request adjusted after compatibility error: {reason}")
        return self.client.chat.completions.create(**kwargs)


def preferred_chat_token_parameter(model, *, configured="auto"):
    """Return the chat-completions token-budget parameter for a model name."""
    allowed = {"auto", "max_tokens", "max_completion_tokens"}
    if configured not in allowed:
        raise ValueError(f"token_parameter must be one of {sorted(allowed)}")
    if configured != "auto":
        return configured

    normalized = model.lower().strip()
    if normalized.startswith(("gpt-5", "o1", "o3", "o4")):
        return "max_completion_tokens"
    return "max_tokens"


def adjust_chat_kwargs_for_bad_request(
    kwargs,
    exc,
):
    """Mutate chat kwargs for common OpenAI model-compatibility errors."""
    message = str(exc).lower()
    if "unsupported parameter" in message and "'max_tokens'" in message:
        if "max_tokens" in kwargs:
            value = kwargs.pop("max_tokens")
            kwargs.setdefault("max_completion_tokens", value)
            return "switched max_tokens to max_completion_tokens"
    if "unsupported parameter" in message and "'max_completion_tokens'" in message:
        if "max_completion_tokens" in kwargs:
            value = kwargs.pop("max_completion_tokens")
            kwargs.setdefault("max_tokens", value)
            return "switched max_completion_tokens to max_tokens"
    if "temperature" in message and (
        "unsupported parameter" in message
        or "unsupported value" in message
        or "only the default" in message
    ):
        if "temperature" in kwargs:
            kwargs.pop("temperature")
            return "removed temperature"
    if "unsupported parameter" in message and "'response_format'" in message:
        if "response_format" in kwargs:
            kwargs.pop("response_format")
            return "removed response_format"
    return None


def generate_labels(
    evidence,
    *,
    output_dir,
    openai_config=None,
    labeling_config=None,
    levels=None,
    node_ids=None,
    batch_size=1,
    resume=True,
):
    """Generate labels top-down and save each accepted response incrementally."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    labeling_config = labeling_config or HierarchyLabelingConfig()
    openai_config = openai_config or OpenAILabelingConfig()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    labels_path = output_dir / "hierarchy_node_descriptions.jsonl"
    raw_path = output_dir / "llm_raw_responses.jsonl"

    selected = select_evidence(evidence, levels=levels, node_ids=node_ids)
    if not resume:
        for path in (labels_path, raw_path):
            if path.exists():
                path.unlink()
    known_labels = (
        load_label_jsonl(labels_path) if resume and labels_path.exists() else {}
    )
    labeler = OpenAIHierarchyLabeler(openai_config)

    for level in LEVEL_ORDER:
        level_batch = [
            item
            for item in selected
            if item["level"] == level and item["node_id"] not in known_labels
        ]
        for chunk in _chunks(level_batch, batch_size):
            prompt = build_label_prompt(
                chunk,
                known_labels=known_labels,
                config=labeling_config,
            )
            response_text, usage = labeler.generate(prompt)
            records = parse_label_response(
                response_text,
                expected_node_ids=[item["node_id"] for item in chunk],
            )
            for record in records:
                record.update(
                    {
                        "schema_version": LABELING_SCHEMA_VERSION,
                        "prompt_version": PROMPT_VERSION,
                        "model": openai_config.model,
                        "generated_at": utc_now_iso(),
                    }
                )
                append_jsonl(labels_path, record)
                known_labels[record["node_id"]] = record
            append_jsonl(
                raw_path,
                {
                    "created_at": utc_now_iso(),
                    "model": openai_config.model,
                    "node_ids": [item["node_id"] for item in chunk],
                    "usage": usage,
                    "response": response_text,
                },
            )

    final_records = [
        known_labels[item["node_id"]]
        for item in selected
        if item["node_id"] in known_labels
    ]
    save_label_artifacts(
        output_dir,
        evidence=selected,
        labels=final_records,
        openai_config=openai_config,
        labeling_config=labeling_config,
    )
    return final_records


def select_evidence(
    evidence,
    *,
    levels=None,
    node_ids=None,
):
    """Filter evidence by level and/or node id while preserving top-down order."""
    allowed_levels = set(
        LEVEL_ORDER if levels is None else [str(level) for level in levels]
    )
    bad_levels = allowed_levels - set(LEVEL_ORDER)
    if bad_levels:
        raise ValueError(f"Unsupported levels: {sorted(bad_levels)}")
    allowed_node_ids = (
        None if node_ids is None else {str(node_id) for node_id in node_ids}
    )
    selected = [
        item
        for item in evidence
        if item["level"] in allowed_levels
        and (allowed_node_ids is None or item["node_id"] in allowed_node_ids)
    ]
    return sorted(selected, key=evidence_sort_key)


def save_evidence_artifacts(
    output_dir,
    *,
    evidence,
    config,
    source_paths=None,
):
    """Save evidence JSONL and a reproducibility manifest."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    evidence_path = output_dir / "node_evidence.jsonl"
    manifest_path = output_dir / "run_manifest.json"
    write_jsonl(evidence_path, evidence)
    manifest = {
        "schema_version": LABELING_SCHEMA_VERSION,
        "prompt_version": PROMPT_VERSION,
        "created_at": utc_now_iso(),
        "nodes": len(evidence),
        "levels": {
            level: sum(1 for item in evidence if item["level"] == level)
            for level in LEVEL_ORDER
        },
        "config": asdict(config),
        "source_paths": {
            name: str(path) for name, path in (source_paths or {}).items()
        },
    }
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")
    return {"evidence": evidence_path, "manifest": manifest_path}


def save_prompt_previews(
    output_dir,
    *,
    evidence,
    count,
    config,
):
    """Save a few prompt previews for manual inspection."""
    output_dir = Path(output_dir)
    preview_dir = output_dir / "prompt_previews"
    preview_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for item in evidence[:count]:
        prompt = build_label_prompt([item], known_labels={}, config=config)
        path = preview_dir / f"{item['node_id']}.md"
        path.write_text(prompt, encoding="utf-8")
        paths.append(path)
    return paths


def save_label_artifacts(
    output_dir,
    *,
    evidence,
    labels,
    openai_config,
    labeling_config,
):
    """Save label records as JSON, JSONL, and Parquet."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    label_by_id = {record["node_id"]: record for record in labels}
    rows = []
    for item in evidence:
        label = label_by_id.get(item["node_id"])
        if not label:
            continue
        rows.append(
            {
                "node_id": item["node_id"],
                "level": item["level"],
                "level_id": int(item["level_id"]),
                "rank": int(item["rank"]),
                "parent_node_id": item.get("parent_node_id"),
                "size": int(item["size"]),
                "current_term_label": item.get("current_term_label", ""),
                **label,
                "evidence_used": json.dumps(
                    label.get("evidence_used", []), ensure_ascii=False
                ),
            }
        )
    frame = pd.DataFrame(rows)
    parquet_path = output_dir / "hierarchy_node_descriptions.parquet"
    json_path = output_dir / "hierarchy_node_descriptions.json"
    frame.to_parquet(parquet_path, index=False)
    payload = {
        "schema_version": LABELING_SCHEMA_VERSION,
        "prompt_version": PROMPT_VERSION,
        "generated_at": utc_now_iso(),
        "model": openai_config.model,
        "labeling_config": asdict(labeling_config),
        "openai_config": {
            **asdict(openai_config),
            "api_key_env": openai_config.api_key_env,
        },
        "labels": rows,
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return {"labels_parquet": parquet_path, "labels_json": json_path}


def build_labeled_hierarchy_payload(
    *,
    hierarchy_payload,
    label_records,
):
    """Merge generated labels into the compact hierarchy browser payload.

    The existing ``node.label`` field is promoted to the human-readable title so
    older frontend code immediately displays the new language. The original
    slash-joined c-TF-IDF label is preserved as ``node.term_label``.
    """
    labels_by_id = {
        record["node_id"]: validate_label_record(record) for record in label_records
    }
    nodes = hierarchy_payload.get("nodes")
    if not isinstance(nodes, list):
        raise ValueError("Hierarchy payload must contain a nodes list.")
    node_ids = {str(node.get("id")) for node in nodes}
    missing = sorted(node_ids - set(labels_by_id))
    extra = sorted(set(labels_by_id) - node_ids)
    if missing or extra:
        raise ValueError(
            "Label records do not match hierarchy nodes. "
            f"Missing: {missing or 'none'}; extra: {extra or 'none'}."
        )

    labeled_payload = dict(hierarchy_payload)
    labeled_nodes = []
    for node in nodes:
        labeled = dict(node)
        record = labels_by_id[str(node["id"])]
        original_label = _safe_str(node.get("label"))
        labeled.update(
            {
                "term_label": original_label,
                "label": record["title"],
                "label_title": record["title"],
                "one_line_summary": record["one_line_summary"],
                "description": record["description"],
                "label_confidence": record["confidence"],
                "label_evidence": record["evidence_used"],
            }
        )
        labeled_nodes.append(labeled)
    labeled_payload["nodes"] = labeled_nodes
    labeled_payload["labeling"] = {
        "schema_version": LABELING_SCHEMA_VERSION,
        "prompt_version": PROMPT_VERSION,
        "generated_at": utc_now_iso(),
        "nodes": len(labeled_nodes),
        "source": "openai_generated_hierarchy_node_descriptions",
        "display_label": "label",
        "original_term_label": "term_label",
    }
    return labeled_payload


def load_label_records(path):
    """Load generated labels from JSONL or the saved JSON payload."""
    path = Path(path)
    if path.suffix == ".jsonl":
        records = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        return records
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    if isinstance(payload, dict) and isinstance(payload.get("labels"), list):
        return payload["labels"]
    if isinstance(payload, list):
        return payload
    raise ValueError(f"Could not find label records in {path}.")


def save_labeled_hierarchy_payload(
    *,
    hierarchy_json_path,
    labels_path,
    output_path,
):
    """Load hierarchy plus label records and save a compact labeled payload."""
    hierarchy_json_path = Path(hierarchy_json_path)
    output_path = Path(output_path)
    with hierarchy_json_path.open("r", encoding="utf-8") as f:
        hierarchy_payload = json.load(f)
    payload = build_labeled_hierarchy_payload(
        hierarchy_payload=hierarchy_payload,
        label_records=load_label_records(labels_path),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    return output_path


def load_label_jsonl(path):
    """Load existing label JSONL records keyed by node id."""
    records = {}
    path = Path(path)
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                raw_record = json.loads(line)
                record = {**raw_record, **validate_label_record(raw_record)}
                records[record["node_id"]] = record
    return records


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
            f.write("\n")


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
        f.write("\n")


def _as_frame(value):
    if not isinstance(value, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame artifact.")
    return value.copy()


def _level_sort_key(series):
    if series.name == "level":
        return series.map({level: index for index, level in enumerate(LEVEL_ORDER)})
    return series


def _children_by_parent(edges):
    children = {}
    for row in edges.itertuples(index=False):
        parent = str(row.parent_node_id)
        children.setdefault(parent, []).append(str(row.child_node_id))
    return children


def _siblings_by_parent(nodes):
    siblings = {}
    for row in nodes.itertuples(index=False):
        parent = _none_if_missing(row.parent_node_id)
        siblings.setdefault(parent, []).append(str(row.node_id))
    return siblings


def _top_artists_by_node(
    membership,
    config,
):
    output = {}
    for level in LEVEL_ORDER:
        id_column = f"{level}_id"
        if id_column not in membership.columns:
            continue
        counts = (
            membership.groupby([id_column, "artist"], dropna=False)
            .size()
            .rename("song_count")
            .reset_index()
        )
        sizes = membership.groupby(id_column).size().rename("node_size")
        counts = counts.merge(sizes, on=id_column, how="left")
        counts["share"] = counts["song_count"] / counts["node_size"]
        counts = counts.sort_values(
            [id_column, "song_count", "artist"],
            ascending=[True, False, True],
            kind="stable",
        )
        for level_id, group in counts.groupby(id_column, sort=False):
            node_id = _node_id(level, int(level_id))
            output[node_id] = [
                {
                    "artist": _safe_str(row.artist),
                    "song_count": int(row.song_count),
                    "share": _round_float(row.share, 4),
                }
                for row in group.head(config.top_artists).itertuples(index=False)
            ]
    return output


def _node_id(level, level_id):
    if level == "region":
        return f"R{level_id + 1:03d}"
    if level == "community":
        return f"C{level_id + 1:03d}"
    if level == "neighborhood":
        return f"N{level_id + 1:04d}"
    raise ValueError(f"Unsupported hierarchy level: {level}")


def _node_metrics(node):
    fields = (
        "embedding_cohesion_mean",
        "conductance",
        "internal_strength_fraction",
        "silhouette_estimate",
        "artist_count",
        "dominant_artist",
        "dominant_artist_share",
        "assignment_stability",
    )
    metrics = {}
    for field in fields:
        value = node.get(field)
        if field in {"artist_count"}:
            metrics[field] = int(value) if not _is_missing(value) else 0
        elif field in {"dominant_artist"}:
            metrics[field] = _safe_str(value)
        else:
            metrics[field] = _round_float(value, 4)
    return metrics


def _node_snapshot(node):
    return {
        "node_id": str(node["node_id"]),
        "level": str(node["level"]),
        "rank": int(node["level_rank"]),
        "size": int(node["size"]),
        "term_label": _safe_str(node.get("term_label")),
        "dominant_artist": _safe_str(node.get("dominant_artist")),
    }


def _term_records(
    terms,
    level,
    level_id,
    limit,
):
    frame = _level_frame(terms, level, level_id).sort_values("term_rank").head(limit)
    return [
        {
            "term": _safe_str(row.term),
            "type": _safe_str(row.term_type),
            "rank": int(row.term_rank),
            "song_count": int(row.song_count),
            "prevalence": _round_float(row.song_prevalence, 4),
            "lift": _round_float(row.prevalence_lift, 3),
            "log_odds_z": _round_float(row.log_odds_z, 2),
            "distinctiveness": _round_float(row.distinctiveness_score, 6),
        }
        for row in frame.itertuples(index=False)
    ]


def _topic_records(
    topics,
    level,
    level_id,
    limit,
):
    frame = _level_frame(topics, level, level_id).sort_values("bridge_rank").head(limit)
    return [
        {
            "topic_id": int(row.topic_id),
            "rank": int(row.bridge_rank),
            "share": _round_float(row.community_mean_share, 4),
            "lift": _round_float(row.lift_vs_corpus, 3),
            "terms": _safe_str(row.top_terms),
        }
        for row in frame.itertuples(index=False)
    ]


def _song_records(
    frame,
    level,
    level_id,
    rank_column,
    limit,
    *,
    extra_fields,
):
    subset = _level_frame(frame, level, level_id).sort_values(rank_column).head(limit)
    records = []
    for row in subset.itertuples(index=False):
        record = {
            "rank": int(getattr(row, rank_column)),
            "doc_id": _safe_str(row.doc_id),
            "title": _safe_str(row.title),
            "artist": _safe_str(row.artist),
        }
        for field in extra_fields:
            if hasattr(row, field):
                record[field] = _round_float(getattr(row, field), 4)
        records.append(record)
    return records


def _level_frame(frame, level, level_id):
    return frame[(frame["level"] == level) & (frame["level_id"] == level_id)].copy()


def _evidence_for_prompt(
    evidence,
    *,
    known_labels,
    config,
):
    parent_id = evidence.get("parent_node_id")
    prompt_evidence = {
        key: evidence[key]
        for key in (
            "node_id",
            "level",
            "rank",
            "size",
            "current_term_label",
            "terminal",
            "metrics",
            "top_terms",
            "nmf_topics",
            "representative_songs",
            "boundary_songs",
            "top_artists",
            "parent_snapshot",
            "child_snapshots",
            "sibling_snapshots",
            "corpus_summary",
        )
    }
    if parent_id and parent_id in known_labels:
        prompt_evidence["generated_parent_label"] = {
            "node_id": parent_id,
            "title": known_labels[parent_id].get("title", ""),
            "one_line_summary": known_labels[parent_id].get("one_line_summary", ""),
        }
    level = evidence["level"]
    prompt_evidence["labeling_guidance"] = _level_guidance(level, config)
    return prompt_evidence


def _level_guidance(level, config):
    if level == "region":
        scope = "broad corpus region; title may combine two large themes"
    elif level == "community":
        scope = (
            "middle semantic community; title should be more specific than its region"
        )
    else:
        scope = "fine-grained neighborhood; title should capture the local texture"
    return {
        "scope": scope,
        "title_words": [config.title_min_words, config.title_max_words],
        "description_sentences": [
            config.description_min_sentences,
            config.description_max_sentences,
        ],
    }


def _compact_json(payload):
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def _chunks(values, size):
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _safe_str(value):
    if _is_missing(value):
        return ""
    return str(value).strip()


def _collapse_space(value):
    return " ".join(_safe_str(value).split())


def _none_if_missing(value):
    return None if _is_missing(value) else str(value)


def _is_missing(value):
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _round_float(value, digits):
    if _is_missing(value):
        return None
    value = float(value)
    if not math.isfinite(value):
        return None
    return round(value, digits)


def _word_count(value):
    return len([token for token in value.replace("/", " ").split() if token])
