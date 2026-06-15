"""Exploratory analysis helpers for fitted StanLyric NMF topics."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import pandas as pd

from src.data import load_corpus, normalize_song_component


def load_topic_analysis_inputs(
    *,
    corpus_path: str | Path,
    model_path: str | Path,
    topic_terms_path: str | Path,
) -> tuple[pd.DataFrame, object, object, pd.DataFrame]:
    """Load the corpus, fitted vectorizer/model, and topic-term definitions."""
    corpus = load_corpus(corpus_path)
    artifact = joblib.load(model_path)
    topic_terms = pd.read_csv(topic_terms_path).sort_values("topic_id").reset_index(
        drop=True
    )
    return corpus, artifact["vectorizer"], artifact["model"], topic_terms


def transform_corpus_topics(
    corpus: pd.DataFrame,
    vectorizer: object,
    model: object,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform lyrics into raw NMF weights and row-normalized topic shares."""
    tfidf = vectorizer.transform(corpus["lyrics"].fillna("").astype(str))
    raw_weights = model.transform(tfidf).astype(np.float32)
    return raw_weights, normalize_topic_weights(raw_weights)


def normalize_topic_weights(weights: np.ndarray) -> np.ndarray:
    """Normalize each document's nonnegative topic weights to sum to one."""
    weights = np.asarray(weights, dtype=np.float32)
    totals = weights.sum(axis=1, keepdims=True)
    return np.divide(
        weights,
        totals,
        out=np.zeros_like(weights),
        where=totals > 0,
    )


def topic_overview_frame(
    corpus: pd.DataFrame,
    normalized_topics: np.ndarray,
    topic_terms: pd.DataFrame,
    top_songs: int = 3,
) -> pd.DataFrame:
    """Summarize every topic with terms, prevalence, and representative songs."""
    _validate_alignment(corpus, normalized_topics)
    covered = normalized_topics.sum(axis=1) > 0
    dominant_topics = normalized_topics.argmax(axis=1)
    rows = []
    for topic_id in range(normalized_topics.shape[1]):
        shares = normalized_topics[:, topic_id]
        top_indices = _top_indices(shares, top_songs)
        song_labels = [
            (
                f"{corpus.iloc[index]['title']} - {corpus.iloc[index]['artist']} "
                f"({100 * shares[index]:.1f}%)"
            )
            for index in top_indices
        ]
        rows.append(
            {
                "topic_id": topic_id,
                "top_terms": _topic_terms(topic_terms, topic_id),
                "corpus_mean_percent": float(100 * shares[covered].mean()),
                "dominant_song_count": int(
                    np.sum(covered & (dominant_topics == topic_id))
                ),
                "dominant_song_percent": float(
                    100
                    * np.sum(covered & (dominant_topics == topic_id))
                    / max(np.sum(covered), 1)
                ),
                "top_songs": " | ".join(song_labels),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["corpus_mean_percent", "topic_id"],
        ascending=[False, True],
    )


def song_topic_profile(
    corpus: pd.DataFrame,
    raw_topics: np.ndarray,
    normalized_topics: np.ndarray,
    topic_terms: pd.DataFrame,
    *,
    title: str,
    artist: str,
) -> tuple[dict[str, float | int | str], pd.DataFrame]:
    """Return a complete 40-topic profile and concentration summary for one song."""
    index = find_song_index(corpus, title=title, artist=artist)
    shares = normalized_topics[index]
    raw_weights = raw_topics[index]
    order = np.argsort(-shares)
    profile = pd.DataFrame(
        {
            "topic_id": order.astype(int),
            "topic_percent": 100 * shares[order],
            "raw_weight": raw_weights[order],
            "top_terms": [
                _topic_terms(topic_terms, int(topic_id)) for topic_id in order
            ],
        }
    )
    profile.insert(0, "rank", np.arange(1, len(profile) + 1))
    nonzero_shares = shares[shares > 0]
    entropy = (
        -float(np.sum(nonzero_shares * np.log(nonzero_shares)))
        / np.log(normalized_topics.shape[1])
        if len(nonzero_shares)
        else 0.0
    )
    summary = {
        "doc_id": str(corpus.iloc[index]["doc_id"]),
        "title": str(corpus.iloc[index]["title"]),
        "artist": str(corpus.iloc[index]["artist"]),
        "dominant_topic_id": int(order[0]),
        "dominant_topic_percent": float(100 * shares[order[0]]),
        "top_three_topic_percent": float(100 * shares[order[:3]].sum()),
        "normalized_topic_entropy": entropy,
        "active_topics": int(np.sum(shares > 0)),
    }
    return summary, profile


def artist_topic_profile(
    corpus: pd.DataFrame,
    normalized_topics: np.ndarray,
    topic_terms: pd.DataFrame,
    *,
    artist: str,
) -> tuple[dict[str, float | int | str], pd.DataFrame]:
    """Compare an artist's mean topic mixture with the complete corpus."""
    _validate_alignment(corpus, normalized_topics)
    artist_key = normalize_song_component(artist)
    artist_mask = (
        corpus["artist"].map(normalize_song_component).eq(artist_key).to_numpy()
    )
    if not artist_mask.any():
        raise ValueError(f"Artist not found in corpus: {artist!r}")

    artist_topics = normalized_topics[artist_mask]
    artist_mean = _normalize_profile(artist_topics.mean(axis=0))
    covered = normalized_topics.sum(axis=1) > 0
    corpus_mean = _normalize_profile(normalized_topics[covered].mean(axis=0))
    dominant_counts = np.bincount(
        artist_topics.argmax(axis=1),
        minlength=normalized_topics.shape[1],
    )
    lift = np.divide(
        artist_mean,
        corpus_mean,
        out=np.zeros_like(artist_mean),
        where=corpus_mean > 0,
    )
    order = np.argsort(-artist_mean)
    profile = pd.DataFrame(
        {
            "topic_id": order.astype(int),
            "artist_mean_percent": 100 * artist_mean[order],
            "corpus_mean_percent": 100 * corpus_mean[order],
            "lift_vs_corpus": lift[order],
            "dominant_song_count": dominant_counts[order].astype(int),
            "top_terms": [
                _topic_terms(topic_terms, int(topic_id)) for topic_id in order
            ],
        }
    )
    artist_rows = corpus.loc[artist_mask]
    summary = {
        "artist": str(artist_rows.iloc[0]["artist"]),
        "song_count": int(artist_mask.sum()),
        "dominant_topic_id": int(order[0]),
        "dominant_topic_mean_percent": float(100 * artist_mean[order[0]]),
        "top_three_topic_percent": float(100 * artist_mean[order[:3]].sum()),
        "profile_entropy": _normalized_entropy(artist_mean),
    }
    return summary, profile


def artist_topic_exemplars(
    corpus: pd.DataFrame,
    normalized_topics: np.ndarray,
    *,
    artist: str,
    topic_ids: Sequence[int],
    top_n: int = 3,
) -> pd.DataFrame:
    """Return an artist's strongest songs for selected topics."""
    artist_key = normalize_song_component(artist)
    corpus_artist_keys = corpus["artist"].map(normalize_song_component)
    artist_indices = np.flatnonzero(corpus_artist_keys.eq(artist_key).to_numpy())
    if not len(artist_indices):
        raise ValueError(f"Artist not found in corpus: {artist!r}")

    rows = []
    for topic_id in topic_ids:
        shares = normalized_topics[artist_indices, topic_id]
        local_indices = _top_indices(shares, min(top_n, len(artist_indices)))
        for rank, local_index in enumerate(local_indices, start=1):
            corpus_index = int(artist_indices[local_index])
            song = corpus.iloc[corpus_index]
            rows.append(
                {
                    "artist": song["artist"],
                    "topic_id": int(topic_id),
                    "rank": rank,
                    "doc_id": song["doc_id"],
                    "title": song["title"],
                    "topic_percent": float(
                        100 * normalized_topics[corpus_index, topic_id]
                    ),
                }
            )
    return pd.DataFrame(rows)


def find_song_index(corpus: pd.DataFrame, *, title: str, artist: str) -> int:
    title_key = normalize_song_component(title)
    artist_key = normalize_song_component(artist)
    mask = corpus["title"].map(normalize_song_component).eq(title_key) & corpus[
        "artist"
    ].map(normalize_song_component).eq(artist_key)
    matches = np.flatnonzero(mask.to_numpy())
    if not len(matches):
        raise ValueError(f"Song not found: {title!r} by {artist!r}")
    if len(matches) > 1:
        raise ValueError(f"Song identity is not unique: {title!r} by {artist!r}")
    return int(matches[0])


def save_exploration_tables(
    *,
    output_dir: str | Path,
    topic_overview: pd.DataFrame,
    song_profiles: pd.DataFrame,
    artist_profiles: pd.DataFrame,
    artist_exemplars: pd.DataFrame,
) -> dict[str, Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "topic_overview": output_dir / "nmf_topic_overview.csv",
        "song_profiles": output_dir / "nmf_selected_song_profiles.csv",
        "artist_profiles": output_dir / "nmf_selected_artist_profiles.csv",
        "artist_exemplars": output_dir / "nmf_selected_artist_exemplars.csv",
    }
    topic_overview.to_csv(paths["topic_overview"], index=False)
    song_profiles.to_csv(paths["song_profiles"], index=False)
    artist_profiles.to_csv(paths["artist_profiles"], index=False)
    artist_exemplars.to_csv(paths["artist_exemplars"], index=False)
    return paths


def _topic_terms(topic_terms: pd.DataFrame, topic_id: int) -> str:
    matches = topic_terms.loc[topic_terms["topic_id"] == topic_id, "top_terms"]
    if matches.empty:
        raise ValueError(f"Missing term definition for topic {topic_id}")
    return str(matches.iloc[0])


def _top_indices(values: np.ndarray, top_n: int) -> np.ndarray:
    top_n = min(top_n, len(values))
    if top_n <= 0:
        return np.array([], dtype=int)
    indices = np.argpartition(-values, top_n - 1)[:top_n]
    return indices[np.argsort(-values[indices])]


def _normalized_entropy(shares: np.ndarray) -> float:
    nonzero = shares[shares > 0]
    if not len(nonzero):
        return 0.0
    return float(-np.sum(nonzero * np.log(nonzero)) / np.log(len(shares)))


def _normalize_profile(shares: np.ndarray) -> np.ndarray:
    total = float(shares.sum())
    return shares / total if total > 0 else shares


def _validate_alignment(corpus: pd.DataFrame, topics: np.ndarray) -> None:
    if len(corpus) != topics.shape[0]:
        raise ValueError(
            f"Corpus/topic row mismatch: {len(corpus):,} versus {topics.shape[0]:,}"
        )
