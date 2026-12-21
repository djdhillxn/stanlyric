import json

import pandas as pd
import pytest

from src.hierarchy_labeling import (
    HierarchyLabelingConfig,
    adjust_chat_kwargs_for_bad_request,
    build_hierarchy_labeling_evidence,
    build_label_prompt,
    build_labeled_hierarchy_payload,
    parse_label_response,
    preferred_chat_token_parameter,
    select_evidence,
    validate_label_record,
)


def toy_artifacts():
    nodes = pd.DataFrame(
        [
            {
                "node_id": "R001",
                "level": "region",
                "level_id": 0,
                "level_rank": 1,
                "parent_node_id": None,
                "size": 3,
                "term_label": "love / heart",
                "embedding_cohesion_mean": 0.61,
                "conductance": 0.2,
                "internal_strength_fraction": 0.8,
                "silhouette_estimate": -0.01,
                "artist_count": 2,
                "dominant_artist": "Artist A",
                "dominant_artist_share": 0.67,
                "assignment_stability": 1.0,
                "is_terminal": False,
            },
            {
                "node_id": "C001",
                "level": "community",
                "level_id": 0,
                "level_rank": 1,
                "parent_node_id": "R001",
                "size": 2,
                "term_label": "devotion / darling",
                "embedding_cohesion_mean": 0.7,
                "conductance": 0.1,
                "internal_strength_fraction": 0.9,
                "silhouette_estimate": 0.02,
                "artist_count": 2,
                "dominant_artist": "Artist A",
                "dominant_artist_share": 0.5,
                "assignment_stability": 0.9,
                "is_terminal": False,
            },
            {
                "node_id": "N0001",
                "level": "neighborhood",
                "level_id": 0,
                "level_rank": 1,
                "parent_node_id": "C001",
                "size": 2,
                "term_label": "darling / kiss",
                "embedding_cohesion_mean": 0.72,
                "conductance": 0.08,
                "internal_strength_fraction": 0.92,
                "silhouette_estimate": 0.03,
                "artist_count": 2,
                "dominant_artist": "Artist B",
                "dominant_artist_share": 0.5,
                "assignment_stability": 1.0,
                "is_terminal": True,
            },
        ]
    )
    terms = pd.DataFrame(
        [
            {
                "level": "region",
                "level_id": 0,
                "community_rank": 1,
                "term_rank": 1,
                "term": "love",
                "term_type": "unigram",
                "distinctiveness_score": 0.1,
                "song_count": 3,
                "song_prevalence": 1.0,
                "prevalence_lift": 2.0,
                "log_odds_z": 4.0,
            },
            {
                "level": "community",
                "level_id": 0,
                "community_rank": 1,
                "term_rank": 1,
                "term": "darling",
                "term_type": "unigram",
                "distinctiveness_score": 0.2,
                "song_count": 2,
                "song_prevalence": 1.0,
                "prevalence_lift": 3.0,
                "log_odds_z": 5.0,
            },
            {
                "level": "neighborhood",
                "level_id": 0,
                "community_rank": 1,
                "term_rank": 1,
                "term": "kiss",
                "term_type": "unigram",
                "distinctiveness_score": 0.3,
                "song_count": 2,
                "song_prevalence": 1.0,
                "prevalence_lift": 4.0,
                "log_odds_z": 6.0,
            },
        ]
    )
    topics = pd.DataFrame(
        [
            {
                "level": level,
                "level_id": 0,
                "community_rank": 1,
                "bridge_rank": 1,
                "topic_id": 4,
                "community_mean_share": 0.2,
                "lift_vs_corpus": 1.5,
                "top_terms": "love, heart, darling",
            }
            for level in ["region", "community", "neighborhood"]
        ]
    )
    representatives = pd.DataFrame(
        [
            {
                "level": level,
                "level_id": 0,
                "community_rank": 1,
                "representative_rank": 1,
                "doc_id": "song_1",
                "title": "Song One",
                "artist": "Artist A",
                "centroid_similarity": 0.8,
            }
            for level in ["region", "community", "neighborhood"]
        ]
    )
    boundaries = pd.DataFrame(
        [
            {
                "level": level,
                "level_id": 0,
                "community_rank": 1,
                "boundary_rank": 1,
                "doc_id": "song_2",
                "title": "Song Two",
                "artist": "Artist B",
                "external_strength_ratio": 0.4,
                "external_edge_count": 3,
                "neighbor_community_count": 1,
            }
            for level in ["region", "community", "neighborhood"]
        ]
    )
    membership = pd.DataFrame(
        {
            "doc_id": ["song_1", "song_2", "song_3"],
            "title": ["Song One", "Song Two", "Song Three"],
            "artist": ["Artist A", "Artist B", "Artist A"],
            "region_id": [0, 0, 0],
            "community_id": [0, 0, 0],
            "neighborhood_id": [0, 0, 0],
        }
    )
    edges = pd.DataFrame(
        [
            {
                "parent_node_id": "R001",
                "child_node_id": "C001",
                "child_level": "community",
            },
            {
                "parent_node_id": "C001",
                "child_node_id": "N0001",
                "child_level": "neighborhood",
            },
        ]
    )
    return {
        "nodes": nodes,
        "terms": terms,
        "nmf_topics": topics,
        "representatives": representatives,
        "boundaries": boundaries,
        "membership": membership,
        "edges": edges,
        "summary": {
            "songs": 3,
            "regions": 1,
            "communities": 1,
            "neighborhoods": 1,
            "strict_nesting": True,
        },
    }


def test_build_hierarchy_labeling_evidence_includes_artists_and_structure():
    evidence = build_hierarchy_labeling_evidence(
        toy_artifacts(),
        HierarchyLabelingConfig(top_artists=2),
    )

    assert [item["node_id"] for item in evidence] == ["R001", "C001", "N0001"]
    region = evidence[0]
    community = evidence[1]
    assert region["top_terms"][0]["term"] == "love"
    assert region["top_artists"][0]["artist"] == "Artist A"
    assert region["child_snapshots"][0]["node_id"] == "C001"
    assert community["parent_snapshot"]["node_id"] == "R001"


def test_prompt_contains_parent_label_when_available():
    evidence = build_hierarchy_labeling_evidence(toy_artifacts())
    community = select_evidence(evidence, node_ids=["C001"])[0]
    prompt = build_label_prompt(
        [community],
        known_labels={
            "R001": {
                "title": "Tender Love Songs",
                "one_line_summary": "A broad region of romantic language.",
            }
        },
    )

    assert "Tender Love Songs" in prompt
    assert '"node_id": "C001"' in prompt


def test_parse_label_response_validates_expected_nodes():
    payload = {
        "labels": [
            {
                "node_id": "R001",
                "title": "Tender Love Songs",
                "one_line_summary": "Romantic language centered on love and devotion.",
                "description": "This region is dominated by love and heart terms. The representative songs point toward romantic pop and rock ballads.",
                "confidence": "high",
                "evidence_used": ["love", "heart", "Song One"],
            }
        ]
    }

    labels = parse_label_response(json.dumps(payload), expected_node_ids=["R001"])

    assert labels[0]["title"] == "Tender Love Songs"
    assert labels[0]["confidence"] == "high"


def test_parse_label_response_rejects_missing_node():
    payload = {"labels": []}

    with pytest.raises(ValueError, match="Missing"):
        parse_label_response(json.dumps(payload), expected_node_ids=["R001"])


def test_validate_label_record_normalizes_string_evidence():
    record = validate_label_record(
        {
            "node_id": "N0001",
            "title": "Darling Kiss Ballads",
            "one_line_summary": "A small romantic neighborhood.",
            "description": "This node is centered on affectionate address. Its representatives are compact and consistent.",
            "confidence": "Medium",
            "evidence_used": "kiss",
        }
    )

    assert record["confidence"] == "medium"
    assert record["evidence_used"] == ["kiss"]


def test_gpt5_models_use_max_completion_tokens():
    assert preferred_chat_token_parameter("gpt-5.5") == "max_completion_tokens"
    assert preferred_chat_token_parameter("o3-mini") == "max_completion_tokens"
    assert preferred_chat_token_parameter("gpt-4o") == "max_tokens"
    assert (
        preferred_chat_token_parameter("gpt-4o", configured="max_completion_tokens")
        == "max_completion_tokens"
    )


def test_bad_request_adjusts_max_tokens_error():
    kwargs = {"model": "gpt-5.5", "max_tokens": 900, "temperature": 0.2}
    exc = RuntimeError(
        "Unsupported parameter: 'max_tokens' is not supported with this model. "
        "Use 'max_completion_tokens' instead."
    )

    reason = adjust_chat_kwargs_for_bad_request(kwargs, exc)

    assert reason == "switched max_tokens to max_completion_tokens"
    assert "max_tokens" not in kwargs
    assert kwargs["max_completion_tokens"] == 900


def test_bad_request_can_remove_temperature():
    kwargs = {"model": "gpt-5.5", "max_completion_tokens": 900, "temperature": 0.2}
    exc = RuntimeError("Unsupported parameter: 'temperature'")

    reason = adjust_chat_kwargs_for_bad_request(kwargs, exc)

    assert reason == "removed temperature"
    assert "temperature" not in kwargs


def test_labeled_hierarchy_payload_preserves_term_label_and_promotes_title():
    hierarchy = {
        "schema_version": 1,
        "nodes": [
            {
                "id": "R001",
                "label": "love / heart",
                "level": "region",
            }
        ],
    }
    labels = [
        {
            "node_id": "R001",
            "title": "Romantic Longing",
            "one_line_summary": "A broad region of love songs.",
            "description": "The node is driven by love and heart language. It is broad and artist-diverse.",
            "confidence": "high",
            "evidence_used": ["love", "heart"],
        }
    ]

    payload = build_labeled_hierarchy_payload(
        hierarchy_payload=hierarchy,
        label_records=labels,
    )

    node = payload["nodes"][0]
    assert node["label"] == "Romantic Longing"
    assert node["term_label"] == "love / heart"
    assert node["one_line_summary"] == "A broad region of love songs."
    assert node["label_confidence"] == "high"
