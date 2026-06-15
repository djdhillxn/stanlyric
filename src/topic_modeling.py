"""TF-IDF feature construction and interpretable NMF topic modeling."""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import Iterable, Sequence

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import norm as sparse_norm
from sklearn.decomposition import NMF
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

from src.text import normalize_text


LYRIC_STOP_WORDS = {
    "ah",
    "ain't",
    "aint",
    "aye",
    "baby",
    "ba",
    "can't",
    "cant",
    "cause",
    "chorus",
    "come",
    "couldn't",
    "couldnt",
    "cuz",
    "da",
    "didn't",
    "didnt",
    "doesn't",
    "doesnt",
    "don't",
    "dont",
    "doo",
    "get",
    "got",
    "gonna",
    "going",
    "gotta",
    "ha",
    "he's",
    "hes",
    "hey",
    "i'd",
    "i'll",
    "i'm",
    "i've",
    "id",
    "ill",
    "im",
    "isn't",
    "isnt",
    "it's",
    "ive",
    "just",
    "know",
    "la",
    "let",
    "let's",
    "lets",
    "na",
    "nah",
    "oh",
    "ooh",
    "outro",
    "make",
    "really",
    "right",
    "said",
    "say",
    "she's",
    "shes",
    "that's",
    "thats",
    "there's",
    "theres",
    "they're",
    "theyre",
    "think",
    "thing",
    "things",
    "time",
    "uh",
    "verse",
    "wanna",
    "want",
    "wasn't",
    "wasnt",
    "we're",
    "weve",
    "won't",
    "wont",
    "whoa",
    "what's",
    "whats",
    "way",
    "woah",
    "woo",
    "wouldn't",
    "wouldnt",
    "yeah",
    "you'd",
    "you'll",
    "you're",
    "you've",
    "youd",
    "youll",
    "youre",
    "youve",
    "yo",
    "tell",
}


@dataclass(frozen=True)
class TfidfFeatureConfig:
    """Shared sparse feature representation for topic modeling and later LSA."""

    min_df: int = 10
    max_df: float = 0.45
    max_features: int = 30_000
    ngram_range: tuple[int, int] = (1, 2)
    sublinear_tf: bool = True
    norm: str = "l2"
    strip_accents: str = "unicode"
    token_pattern: str = r"(?u)\b[a-z][a-z0-9']+\b"
    include_lyric_stop_words: bool = True


@dataclass(frozen=True)
class NMFSearchConfig:
    """Candidate grid and fit settings for NMF topic-count selection."""

    topic_counts: tuple[int, ...] = (20, 30, 40, 50, 60)
    random_seeds: tuple[int, ...] = (42, 123)
    top_n_terms: int = 10
    max_iter: int = 250
    tol: float = 1e-4
    init: str = "nndsvdar"
    solver: str = "cd"


@dataclass
class NMFSearchResult:
    run_metrics: pd.DataFrame
    summary: pd.DataFrame
    topic_terms: pd.DataFrame


def build_tfidf_features(
    texts: Iterable[str],
    config: TfidfFeatureConfig | None = None,
) -> tuple[TfidfVectorizer, csr_matrix]:
    """Fit the shared TF-IDF vectorizer and return a CSR document-term matrix."""
    config = config or TfidfFeatureConfig()
    stop_words: set[str] | str = set(ENGLISH_STOP_WORDS)
    if config.include_lyric_stop_words:
        stop_words.update(LYRIC_STOP_WORDS)

    vectorizer = TfidfVectorizer(
        preprocessor=normalize_text,
        lowercase=False,
        stop_words=list(sorted(stop_words)),
        strip_accents=config.strip_accents,
        ngram_range=config.ngram_range,
        min_df=config.min_df,
        max_df=config.max_df,
        max_features=config.max_features,
        sublinear_tf=config.sublinear_tf,
        norm=config.norm,
        token_pattern=config.token_pattern,
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix.tocsr()


def fit_nmf(
    matrix: csr_matrix,
    n_topics: int,
    random_state: int,
    config: NMFSearchConfig | None = None,
) -> tuple[NMF, np.ndarray, bool]:
    """Fit one NMF model and return model, document-topic weights, and convergence."""
    config = config or NMFSearchConfig()
    model = NMF(
        n_components=n_topics,
        init=config.init,
        solver=config.solver,
        beta_loss="frobenius",
        tol=config.tol,
        max_iter=config.max_iter,
        random_state=random_state,
        alpha_W=0.0,
        alpha_H="same",
        l1_ratio=0.0,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        document_topics = model.fit_transform(matrix)
    converged = not any(issubclass(item.category, ConvergenceWarning) for item in caught)
    return model, document_topics, converged


def evaluate_nmf_models(
    matrix: csr_matrix,
    feature_names: Sequence[str],
    config: NMFSearchConfig | None = None,
) -> NMFSearchResult:
    """Evaluate candidate topic counts across seeds with interpretable metrics."""
    config = config or NMFSearchConfig()
    matrix_norm = float(sparse_norm(matrix))
    run_rows: list[dict] = []
    topic_frames: list[pd.DataFrame] = []
    components_by_count: dict[int, list[np.ndarray]] = {}

    for n_topics in config.topic_counts:
        components_by_count[n_topics] = []
        for seed in config.random_seeds:
            print(f"Fitting NMF: topics={n_topics}, seed={seed}")
            model, _, converged = fit_nmf(matrix, n_topics, seed, config)
            components = model.components_.astype(np.float32, copy=True)
            components_by_count[n_topics].append(components)
            coherence = topic_coherence_npmi(
                matrix,
                components,
                top_n=config.top_n_terms,
            )
            diversity = topic_diversity(components, top_n=config.top_n_terms)
            run_rows.append(
                {
                    "n_topics": n_topics,
                    "seed": seed,
                    "coherence_npmi": coherence,
                    "topic_diversity": diversity,
                    "reconstruction_error": float(model.reconstruction_err_),
                    "normalized_reconstruction_error": (
                        float(model.reconstruction_err_) / max(matrix_norm, 1e-12)
                    ),
                    "n_iter": int(model.n_iter_),
                    "converged": bool(converged),
                }
            )
            topic_frames.append(
                topic_terms_frame(
                    components,
                    feature_names,
                    top_n=config.top_n_terms,
                    n_topics=n_topics,
                    seed=seed,
                )
            )

    run_metrics = pd.DataFrame(run_rows)
    stability = {
        n_topics: mean_topic_stability(component_runs)
        for n_topics, component_runs in components_by_count.items()
    }
    summary = (
        run_metrics.groupby("n_topics", as_index=False)
        .agg(
            coherence_npmi_mean=("coherence_npmi", "mean"),
            coherence_npmi_std=("coherence_npmi", "std"),
            topic_diversity_mean=("topic_diversity", "mean"),
            reconstruction_error_mean=("reconstruction_error", "mean"),
            normalized_reconstruction_error_mean=(
                "normalized_reconstruction_error",
                "mean",
            ),
            n_iter_mean=("n_iter", "mean"),
            convergence_rate=("converged", "mean"),
        )
        .sort_values("n_topics")
        .reset_index(drop=True)
    )
    summary["coherence_npmi_std"] = summary["coherence_npmi_std"].fillna(0.0)
    summary["topic_stability"] = summary["n_topics"].map(stability)
    summary["selection_score"] = _selection_scores(summary)
    summary["recommended"] = False
    best_topics = select_topic_count(summary)
    summary.loc[summary["n_topics"] == best_topics, "recommended"] = True
    return NMFSearchResult(
        run_metrics=run_metrics,
        summary=summary,
        topic_terms=pd.concat(topic_frames, ignore_index=True),
    )


def topic_coherence_npmi(
    matrix: csr_matrix,
    components: np.ndarray,
    top_n: int = 10,
) -> float:
    """Calculate mean normalized PMI across top-word pairs for every topic."""
    top_indices = top_term_indices(components, top_n=top_n)
    unique_indices = np.unique(top_indices)
    local_lookup = {int(term): i for i, term in enumerate(unique_indices)}
    binary = matrix[:, unique_indices].astype(bool).astype(np.int32)
    document_frequency = np.asarray(binary.sum(axis=0)).ravel().astype(np.float64)
    cooccurrence = (binary.T @ binary).toarray().astype(np.float64)
    n_documents = matrix.shape[0]
    topic_scores = []

    for topic_indices in top_indices:
        pair_scores = []
        for first, second in combinations(topic_indices, 2):
            first_local = local_lookup[int(first)]
            second_local = local_lookup[int(second)]
            joint_count = cooccurrence[first_local, second_local]
            if joint_count <= 0:
                pair_scores.append(-1.0)
                continue
            joint_probability = joint_count / n_documents
            first_probability = document_frequency[first_local] / n_documents
            second_probability = document_frequency[second_local] / n_documents
            pmi = math.log(
                joint_probability / max(first_probability * second_probability, 1e-12)
            )
            npmi = pmi / max(-math.log(joint_probability), 1e-12)
            pair_scores.append(float(np.clip(npmi, -1.0, 1.0)))
        topic_scores.append(float(np.mean(pair_scores)) if pair_scores else -1.0)
    return float(np.mean(topic_scores)) if topic_scores else -1.0


def topic_diversity(components: np.ndarray, top_n: int = 10) -> float:
    """Fraction of unique words among all topic top-word positions."""
    indices = top_term_indices(components, top_n=top_n)
    return float(len(np.unique(indices)) / indices.size) if indices.size else 0.0


def mean_topic_stability(component_runs: Sequence[np.ndarray]) -> float:
    """Match topics between seed runs and average their cosine similarities."""
    if len(component_runs) < 2:
        return 1.0
    scores = [
        matched_topic_similarity(first, second)
        for first, second in combinations(component_runs, 2)
    ]
    return float(np.mean(scores))


def matched_topic_similarity(first: np.ndarray, second: np.ndarray) -> float:
    """Cosine-match two topic sets using an optimal one-to-one assignment."""
    first_normalized = normalize(first, norm="l2", axis=1)
    second_normalized = normalize(second, norm="l2", axis=1)
    similarities = first_normalized @ second_normalized.T
    rows, columns = linear_sum_assignment(-similarities)
    return float(np.mean(similarities[rows, columns]))


def top_term_indices(components: np.ndarray, top_n: int = 10) -> np.ndarray:
    top_n = min(top_n, components.shape[1])
    partitioned = np.argpartition(-components, top_n - 1, axis=1)[:, :top_n]
    weights = np.take_along_axis(components, partitioned, axis=1)
    order = np.argsort(-weights, axis=1)
    return np.take_along_axis(partitioned, order, axis=1)


def topic_terms_frame(
    components: np.ndarray,
    feature_names: Sequence[str],
    top_n: int = 10,
    n_topics: int | None = None,
    seed: int | None = None,
) -> pd.DataFrame:
    """Return one inspectable row per topic with ranked terms and weights."""
    feature_names = np.asarray(feature_names)
    indices = top_term_indices(components, top_n=top_n)
    rows = []
    for topic_id, topic_indices in enumerate(indices):
        weights = components[topic_id, topic_indices]
        rows.append(
            {
                "n_topics": n_topics or components.shape[0],
                "seed": seed,
                "topic_id": topic_id,
                "top_terms": ", ".join(feature_names[topic_indices]),
                "top_term_weights": json.dumps(
                    [round(float(weight), 6) for weight in weights]
                ),
            }
        )
    return pd.DataFrame(rows)


def document_topic_frame(
    corpus: pd.DataFrame,
    document_topics: np.ndarray,
    top_n: int = 3,
) -> pd.DataFrame:
    """Build a compact per-song profile containing its strongest topics."""
    top_n = min(top_n, document_topics.shape[1])
    topic_indices = np.argpartition(-document_topics, top_n - 1, axis=1)[:, :top_n]
    top_weights = np.take_along_axis(document_topics, topic_indices, axis=1)
    order = np.argsort(-top_weights, axis=1)
    topic_indices = np.take_along_axis(topic_indices, order, axis=1)
    top_weights = np.take_along_axis(top_weights, order, axis=1)

    frame = corpus[["doc_id", "title", "artist"]].reset_index(drop=True).copy()
    for rank in range(top_n):
        frame[f"topic_{rank + 1}_id"] = topic_indices[:, rank].astype(np.int16)
        frame[f"topic_{rank + 1}_weight"] = top_weights[:, rank].astype(np.float32)
    return frame


def representative_songs_frame(
    corpus: pd.DataFrame,
    document_topics: np.ndarray,
    top_n: int = 5,
) -> pd.DataFrame:
    """Return the highest-weight songs for each topic for manual inspection."""
    rows = []
    top_n = min(top_n, len(corpus))
    for topic_id in range(document_topics.shape[1]):
        indices = np.argpartition(-document_topics[:, topic_id], top_n - 1)[:top_n]
        indices = indices[np.argsort(-document_topics[indices, topic_id])]
        for rank, document_index in enumerate(indices, start=1):
            song = corpus.iloc[int(document_index)]
            rows.append(
                {
                    "topic_id": topic_id,
                    "rank": rank,
                    "doc_id": song["doc_id"],
                    "title": song["title"],
                    "artist": song["artist"],
                    "topic_weight": float(document_topics[document_index, topic_id]),
                }
            )
    return pd.DataFrame(rows)


def select_topic_count(
    summary: pd.DataFrame,
    coherence_tolerance: float = 0.005,
) -> int:
    """Choose the smallest stable model effectively tied for best coherence."""
    if summary.empty:
        raise ValueError("Cannot select a topic count from an empty summary.")
    best_coherence = summary["coherence_npmi_mean"].max()
    eligible = summary[
        summary["coherence_npmi_mean"] >= best_coherence - coherence_tolerance
    ].copy()
    eligible = eligible.sort_values(
        [
            "topic_stability",
            "topic_diversity_mean",
            "normalized_reconstruction_error_mean",
            "n_topics",
        ],
        ascending=[False, False, True, True],
    )
    return int(eligible.iloc[0]["n_topics"])


def save_topic_model_artifacts(
    *,
    output_dir: str | Path,
    vectorizer: TfidfVectorizer,
    model: NMF,
    feature_config: TfidfFeatureConfig,
    search_config: NMFSearchConfig,
    search_result: NMFSearchResult,
    final_topic_terms: pd.DataFrame,
    document_topics: pd.DataFrame,
    representative_songs: pd.DataFrame,
) -> dict[str, Path]:
    """Persist the fitted model and compact, inspectable analysis artifacts."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "model": output_dir / "stanlyric_nmf_model.joblib",
        "model_selection": output_dir / "nmf_model_selection.csv",
        "run_metrics": output_dir / "nmf_run_metrics.csv",
        "topic_terms": output_dir / "nmf_topic_terms.csv",
        "document_topics": output_dir / "nmf_document_topics.parquet",
        "representative_songs": output_dir / "nmf_representative_songs.csv",
        "config": output_dir / "nmf_config.json",
    }
    joblib.dump({"vectorizer": vectorizer, "model": model}, paths["model"])
    search_result.summary.to_csv(paths["model_selection"], index=False)
    search_result.run_metrics.to_csv(paths["run_metrics"], index=False)
    final_topic_terms.to_csv(paths["topic_terms"], index=False)
    document_topics.to_parquet(paths["document_topics"], index=False)
    representative_songs.to_csv(paths["representative_songs"], index=False)
    paths["config"].write_text(
        json.dumps(
            {
                "tfidf": asdict(feature_config),
                "nmf_search": asdict(search_config),
                "selected_topics": int(model.n_components),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return paths


def _selection_scores(summary: pd.DataFrame) -> np.ndarray:
    coherence = _minmax(summary["coherence_npmi_mean"], higher_is_better=True)
    stability = _minmax(summary["topic_stability"], higher_is_better=True)
    diversity = _minmax(summary["topic_diversity_mean"], higher_is_better=True)
    reconstruction = _minmax(
        summary["normalized_reconstruction_error_mean"],
        higher_is_better=False,
    )
    return 0.50 * coherence + 0.25 * stability + 0.15 * diversity + 0.10 * reconstruction


def _minmax(values: pd.Series, *, higher_is_better: bool) -> np.ndarray:
    array = values.to_numpy(dtype=float)
    span = float(np.max(array) - np.min(array))
    if span <= 1e-12:
        scaled = np.ones_like(array)
    else:
        scaled = (array - np.min(array)) / span
    return scaled if higher_is_better else 1.0 - scaled
