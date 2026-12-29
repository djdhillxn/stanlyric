"""Export static, strictly lyric-free JSON artifacts for the GitHub Pages portfolio."""

import gzip
import json
from datetime import UTC, datetime
from pathlib import Path

from stan.ir.bm25 import StanBM25Index, load_corpus_tables
from stan.ir.evaluate import run_benchmarks
from stan.ir.insights import build_ir_insights
from stan.paths import PROCESSED

FORBIDDEN_DOC_KEYS = frozenset({"lyrics", "full_lyrics", "snippet", "text", "raw_lyrics"})


def build_web_index_payload(index, include_full_lyrics=False, lines_df=None):
    """Serialize `StanBM25Index` into the compact browser-ready JSON schema."""
    raw_lyrics_by_id = {}
    if include_full_lyrics and lines_df is not None:
        raw_lyrics_by_id = (
            lines_df.sort_values(["song_id", "line"])
            .groupby("song_id")["text"]
            .agg("\n".join)
            .to_dict()
        )

    docs = []
    for doc in index.docs:
        item = dict(doc)
        if include_full_lyrics:
            item["lyrics"] = raw_lyrics_by_id.get(doc["doc_id"], "")
        docs.append(item)

    n_songs = sum(1 for d in docs if not d["is_skit"])
    n_skits = len(docs) - n_songs
    return {
        "schema_version": 2,
        "metadata": {
            "project": "Stan",
            "description": (
                "Eminem-specialized static BM25 + phrase-bigram search artifact "
                "for GitHub Pages (1996-2026)."
            ),
            "generated_at": datetime.now(UTC).isoformat(),
            "n_docs": len(docs),
            "n_songs": n_songs,
            "n_skits": n_skits,
            "vocabulary_size": len(index.vocab),
            "bigram_count": len(index.bigrams),
            "avgdl": round(index.avgdl, 4),
            "avgdl_skit": round(index.avgdl_skit, 4),
            "avgdl_bigram": round(index.avgdl_bigram, 4),
            "avgdl_bigram_skit": round(index.avgdl_bigram_skit, 4),
            "include_full_lyrics": bool(include_full_lyrics),
            "sources": ["MusicBrainz", "LRCLIB", "Wikipedia", "CMU Pronouncing Dictionary"],
            "license_note": (
                "Public artifact holds derived token statistics, line numbers, timestamps, "
                "and discography metadata only; copyrighted lyrics are omitted."
            ),
        },
        "bm25": {
            "k1": index.params.k1,
            "b": index.params.b,
            "k1_bigram": index.params.k1_bigram,
            "b_bigram": index.params.b_bigram,
            "epsilon": index.params.epsilon,
            "phrase_weight": index.params.phrase_weight,
            "unigram_idf_floor": round(index.unigram_idf_floor, 8),
            "bigram_idf_floor": round(index.bigram_idf_floor, 8),
        },
        "aliases": index.aliases,
        "avgdl": round(index.avgdl, 4),
        "avgdl_skit": round(index.avgdl_skit, 4),
        "avgdl_bigram": round(index.avgdl_bigram, 4),
        "avgdl_bigram_skit": round(index.avgdl_bigram_skit, 4),
        "doc_lens": index.doc_lens,
        "docs": docs,
        "vocab": index.vocab,
        "idf": index.idf,
        "postings": index.postings,
        "bigrams": index.bigrams,
    }


def build_sample_payload():
    """Tiny 4-track lyric-free fallback artifact matching `schema_version: 2`."""
    vocab = ["dear", "moms", "my", "palms", "real", "salsa", "shady", "slim", "spaghetti", "sweaty"]
    return {
        "schema_version": 2,
        "metadata": {
            "project": "Stan (Sample Fallback)",
            "description": "Minimal lyric-free fallback index.",
            "generated_at": datetime.now(UTC).isoformat(),
            "n_docs": 4,
            "n_songs": 4,
            "n_skits": 0,
            "vocabulary_size": len(vocab),
            "bigram_count": 4,
            "avgdl": 4.0,
            "avgdl_bigram": 3.0,
            "include_full_lyrics": False,
        },
        "bm25": {
            "k1": 1.5,
            "b": 0.75,
            "k1_bigram": 1.2,
            "b_bigram": 0.75,
            "epsilon": 0.25,
            "phrase_weight": 0.35,
            "unigram_idf_floor": 0.1,
            "bigram_idf_floor": 0.1,
        },
        "aliases": {"cuz": "because", "callin": "calling", "Em": "em", "em": "them"},
        "avgdl": 4.0,
        "avgdl_bigram": 3.0,
        "doc_lens": [4, 3, 4, 3],
        "docs": [
            {
                "doc_id": "eminem/lose-yourself",
                "title": "Lose Yourself",
                "artist": "Eminem",
                "guests": [],
                "album": "8 Mile",
                "disc": 1,
                "track": 1,
                "release_date": "2002-10-28",
                "year": 2002,
                "tier": 2,
                "tier_label": "D12 / BME / Soundtrack",
                "is_skit": False,
                "seconds": 326,
                "recording_id": "",
                "producers": ["Eminem", "Jeff Bass"],
                "links": [],
                "word_count": 797,
                "timed": True,
                "lines": [[1, 1, 33.4], [5, 1, 45.2]],
            },
            {
                "doc_id": "the-marshall-mathers-lp/stan",
                "title": "Stan",
                "artist": "Eminem",
                "guests": ["Dido"],
                "album": "The Marshall Mathers LP",
                "disc": 1,
                "track": 3,
                "release_date": "2000-05-23",
                "year": 2000,
                "tier": 1,
                "tier_label": "Studio Album",
                "is_skit": False,
                "seconds": 404,
                "recording_id": "",
                "producers": ["The 45 King", "Eminem"],
                "links": [],
                "word_count": 1350,
                "timed": True,
                "lines": [[1, 1, 29.0]],
            },
            {
                "doc_id": "the-slim-shady-lp/the-real-slim-shady",
                "title": "The Real Slim Shady",
                "artist": "Eminem",
                "guests": [],
                "album": "The Slim Shady LP",
                "disc": 1,
                "track": 8,
                "release_date": "2000-04-18",
                "year": 2000,
                "tier": 1,
                "tier_label": "Studio Album",
                "is_skit": False,
                "seconds": 284,
                "recording_id": "",
                "producers": ["Dr. Dre", "Mel-Man"],
                "links": [],
                "word_count": 960,
                "timed": True,
                "lines": [[1, 1, 8.5]],
            },
            {
                "doc_id": "d12-world/my-band",
                "title": "My Band",
                "artist": "D12",
                "guests": [],
                "album": "D12 World",
                "disc": 1,
                "track": 4,
                "release_date": "2004-04-27",
                "year": 2004,
                "tier": 2,
                "tier_label": "D12 / BME / Soundtrack",
                "is_skit": False,
                "seconds": 298,
                "recording_id": "",
                "producers": ["Eminem"],
                "links": [],
                "word_count": 920,
                "timed": True,
                "lines": [[40, 5, 240.0]],
            },
        ],
        "vocab": vocab,
        "idf": [1.1, 1.1, 1.1, 1.1, 1.1, 1.1, 0.5, 0.5, 1.1, 1.1],
        "postings": [
            [[1, 1, [1]]],
            [[0, 1, [5]]],
            [[3, 2, [40]]],
            [[0, 1, [1]]],
            [[2, 2, [1]]],
            [[3, 3, [40]]],
            [[2, 2, [1]]],
            [[1, 1, [1]], [2, 2, [1]]],
            [[0, 1, [5]]],
            [[0, 1, [1]]],
        ],
        "bigrams": {
            "1,8": [0, 1],
            "3,9": [0, 1],
            "0,7": [1, 1],
            "4,7": [2, 2],
        },
    }


def assert_no_lyric_leakage(index_payload, lines_df):
    """Hard copyright backstop: verify zero lyric text fields or multi-word lines leaked."""
    if index_payload.get("metadata", {}).get("include_full_lyrics"):
        raise ValueError("Refusing to validate a full-lyrics payload as a public export.")

    for doc in index_payload.get("docs", ()):
        bad = FORBIDDEN_DOC_KEYS & set(doc.keys())
        if bad:
            raise ValueError(f"Forbidden lyric keys {sorted(bad)} found in doc {doc.get('doc_id')}")
        for entry in doc.get("lines", ()):
            if len(entry) != 3 or any(isinstance(v, str) for v in entry):
                raise ValueError(f"String content found in doc.lines for {doc.get('doc_id')}")

    # Sample long distinctive lyric lines (>= 35 chars, >= 6 words, not equal to a song title)
    titles = {str(d.get("title", "")).strip().lower() for d in index_payload.get("docs", ())}
    serialized = json.dumps(index_payload, ensure_ascii=False).lower()
    checked = 0
    for text in lines_df["text"].dropna().unique():
        clean = str(text).strip().lower()
        if len(clean) >= 38 and len(clean.split()) >= 7 and clean not in titles:
            if clean in serialized:
                raise ValueError(f"Raw lyric line leaked into public JSON: {clean[:32]!r}...")
            checked += 1
            if checked >= 500:
                break


def export_portfolio_artifacts(
    output_dir,
    processed_dir=PROCESSED,
    include_full_lyrics=False,
):
    """Build and write `stan_web_index.json`, `stan_ir_insights.json`, and sample JSON."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tables = load_corpus_tables(processed_dir)
    index = StanBM25Index(
        tables["songs"],
        tables["lyrics"],
        tables["lines"],
        tables["words"],
    )

    web_payload = build_web_index_payload(
        index,
        include_full_lyrics=include_full_lyrics,
        lines_df=tables["lines"],
    )
    if not include_full_lyrics:
        assert_no_lyric_leakage(web_payload, tables["lines"])

    benchmarks = run_benchmarks(index, tables["lines"])
    insights = build_ir_insights(
        index,
        tables["songs"],
        tables["lines"],
        tables["words"],
    )
    insights_payload = {
        "schema_version": 1,
        "generated_at": datetime.now(UTC).isoformat(),
        "benchmarks": benchmarks,
        **insights,
    }

    index_name = "stan_web_index_with_lyrics.json" if include_full_lyrics else "stan_web_index.json"
    index_path = output_dir / index_name
    insights_path = output_dir / "stan_ir_insights.json"
    sample_path = output_dir / "stan_web_index.sample.json"

    index_bytes = json.dumps(web_payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    index_path.write_bytes(index_bytes)
    insights_path.write_text(
        json.dumps(insights_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    sample_path.write_text(
        json.dumps(build_sample_payload(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    gz_kb = len(gzip.compress(index_bytes, compresslevel=9)) / 1024
    return {
        "index_path": index_path,
        "insights_path": insights_path,
        "sample_path": sample_path,
        "n_docs": index.size,
        "vocab_size": len(index.vocab),
        "bigram_count": len(index.bigrams),
        "raw_kb": round(len(index_bytes) / 1024, 1),
        "gzip_kb": round(gz_kb, 1),
        "benchmarks": benchmarks,
    }
