"""Hybrid unigram + phrase-bigram BM25-Okapi engine with lyric-free line locators."""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from urllib.parse import urlparse

import duckdb
import numpy as np
import pandas as pd

from stan.ir.normalize import build_aliases, canonical_spelling_tokens, normalize_query
from stan.paths import PROCESSED

PLATFORMS = (
    ("spotify.com", "Spotify"),
    ("music.apple.com", "Apple Music"),
    ("tidal.com", "Tidal"),
    ("deezer.com", "Deezer"),
    ("youtube.com", "YouTube"),
    ("youtu.be", "YouTube"),
)

TIER_LABELS = {
    1: "Studio Album",
    2: "D12 / BME / Soundtrack",
    3: "Guest Verse",
}


@dataclass(frozen=True)
class BM25Params:
    k1: float = 1.5
    b: float = 0.75
    k1_bigram: float = 1.2
    b_bigram: float = 0.75
    epsilon: float = 0.25
    phrase_weight: float = 0.35


def load_corpus_tables(processed_dir=PROCESSED):
    """Load the four corpus Parquet tables needed to build the retrieval index."""
    return {
        name: duckdb.read_parquet(str(processed_dir / f"{name}.parquet")).df()
        for name in ("songs", "lyrics", "lines", "words")
    }


def clean_streaming_links(links, recording_id=""):
    """Keep at most one clean official link per streaming platform, plus MusicBrainz."""
    seen = set()
    chosen = []
    for url in links if links is not None else []:
        if not isinstance(url, str) or not url.startswith("http"):
            continue
        host = urlparse(url).netloc.lower()
        label = next((name for domain, name in PLATFORMS if domain in host), None)
        if label and label not in seen:
            seen.add(label)
            chosen.append({"label": label, "url": url})
    if isinstance(recording_id, str) and recording_id:
        chosen.append(
            {
                "label": "MusicBrainz",
                "url": f"https://musicbrainz.org/recording/{recording_id}",
            }
        )
    return chosen


def _compute_idf_map(df_counts, n_docs, epsilon):
    idf = {}
    idf_sum = 0.0
    negatives = []
    for key, freq in df_counts.items():
        val = math.log((n_docs - freq + 0.5) / (freq + 0.5))
        idf[key] = val
        idf_sum += val
        if val < 0:
            negatives.append(key)
    floor = epsilon * (idf_sum / max(len(idf), 1))
    for key in negatives:
        idf[key] = floor
    return idf, max(floor, 0.0)


def _unique_preserve_order(items):
    seen = set()
    out = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


class StanBM25Index:
    """Self-contained Eminem BM25-Okapi + adjacent-bigram retrieval engine."""

    def __init__(self, songs_df, lyrics_df, lines_df, words_df, params=None):
        self.params = params or BM25Params()
        self.aliases = build_aliases(words_df)

        merged = songs_df.merge(lyrics_df, on="song_id", how="inner")
        merged = merged.sort_values(
            ["release_date", "album", "disc", "track", "title", "song_id"],
            na_position="last",
        ).reset_index(drop=True)

        sid_to_idx = {sid: idx for idx, sid in enumerate(merged["song_id"])}
        n_docs = len(merged)
        if n_docs == 0:
            raise ValueError("Cannot build StanBM25Index from an empty corpus.")

        # Lyric-free structural line metadata: [line_no, stanza_no, start_sec_or_None]
        lines_by_doc = [[] for _ in range(n_docs)]
        line_lookup_by_doc = [{} for _ in range(n_docs)]
        sorted_lines = lines_df.sort_values(["song_id", "line"])
        for row in sorted_lines.itertuples(index=False):
            di = sid_to_idx.get(row.song_id)
            if di is None:
                continue
            ln = int(row.line)
            stanza = int(row.stanza) if pd.notna(row.stanza) else 0
            start = round(float(row.start), 1) if pd.notna(row.start) else None
            entry = [ln, stanza, start]
            lines_by_doc[di].append(entry)
            line_lookup_by_doc[di][ln] = entry

        # Canonical tokens and line numbers per document from `words.spelling`
        doc_tokens = [[] for _ in range(n_docs)]
        doc_token_lines = [[] for _ in range(n_docs)]
        sorted_words = words_df.sort_values(["song_id", "line", "word"])
        for row in sorted_words.itertuples(index=False):
            di = sid_to_idx.get(row.song_id)
            if di is None:
                continue
            ln = int(row.line)
            for tok in canonical_spelling_tokens(row.spelling):
                doc_tokens[di].append(tok)
                doc_token_lines[di].append(ln)

        self.docs = []
        for idx, row in enumerate(merged.itertuples(index=False)):
            is_skit = bool(row.is_skit)
            tier = int(row.tier)
            rec_id = row.recording_id if pd.notna(row.recording_id) else ""
            raw_links = list(row.links) if row.links is not None else []
            self.docs.append(
                {
                    "doc_id": row.song_id,
                    "title": row.title,
                    "artist": row.artist,
                    "guests": list(row.guests) if row.guests is not None else [],
                    "album": row.album if pd.notna(row.album) else "",
                    "disc": int(row.disc) if pd.notna(row.disc) else None,
                    "track": int(row.track) if pd.notna(row.track) else None,
                    "release_date": row.release_date if pd.notna(row.release_date) else "",
                    "year": int(row.year) if pd.notna(row.year) else None,
                    "tier": tier,
                    "tier_label": "Skit" if is_skit else TIER_LABELS.get(tier, "Track"),
                    "is_skit": is_skit,
                    "seconds": int(row.seconds) if pd.notna(row.seconds) else None,
                    "recording_id": rec_id,
                    "producers": list(row.producers) if row.producers is not None else [],
                    "links": clean_streaming_links(raw_links, rec_id),
                    "word_count": int(row.words) if pd.notna(row.words) else len(doc_tokens[idx]),
                    "timed": bool(row.timed) if pd.notna(row.timed) else False,
                    "lines": lines_by_doc[idx],
                }
            )

        self._line_lookup = line_lookup_by_doc
        self.doc_tokens = doc_tokens
        self.doc_lens = [len(toks) for toks in doc_tokens]
        song_lens = [dl for dl, d in zip(self.doc_lens, self.docs, strict=True) if not d["is_skit"]]
        skit_lens = [dl for dl, d in zip(self.doc_lens, self.docs, strict=True) if d["is_skit"]]
        all_avg = sum(self.doc_lens) / n_docs
        self.avgdl = sum(song_lens) / len(song_lens) if song_lens else all_avg
        self.avgdl_skit = sum(skit_lens) / len(skit_lens) if skit_lens else self.avgdl
        self.bigram_doc_lens = [max(dl - 1, 0) for dl in self.doc_lens]
        self.avgdl_bigram = max(self.avgdl - 1.0, 1.0)
        self.avgdl_bigram_skit = max(self.avgdl_skit - 1.0, 1.0)

        # Unigram postings: term -> [[doc_idx, tf, [sorted_distinct_lines]], ...]
        uni_df = Counter()
        uni_postings_map = defaultdict(list)
        for di, (toks, lns) in enumerate(zip(doc_tokens, doc_token_lines, strict=True)):
            tf_counts = Counter(toks)
            term_lines = defaultdict(set)
            for tok, ln in zip(toks, lns, strict=True):
                term_lines[tok].add(ln)
            for tok, tf in tf_counts.items():
                uni_df[tok] += 1
                uni_postings_map[tok].append([di, int(tf), sorted(term_lines[tok])])

        self.vocab = sorted(uni_df.keys())
        self.term_to_id = {term: i for i, term in enumerate(self.vocab)}
        idf_map, self.unigram_idf_floor = _compute_idf_map(uni_df, n_docs, self.params.epsilon)
        self.idf = [round(float(idf_map[term]), 8) for term in self.vocab]
        self.postings = [uni_postings_map[term] for term in self.vocab]

        # Bigram postings: "id1,id2" -> flat [doc_idx_0, tf_0, doc_idx_1, tf_1, ...]
        bg_df = Counter()
        bg_postings_map = defaultdict(list)
        for di, toks in enumerate(doc_tokens):
            if len(toks) < 2:
                continue
            ids = [self.term_to_id[tok] for tok in toks]
            bg_counts = Counter(f"{ids[k]},{ids[k + 1]}" for k in range(len(ids) - 1))
            for key, tf in bg_counts.items():
                bg_df[key] += 1
                bg_postings_map[key].extend((di, int(tf)))

        _, self.bigram_idf_floor = _compute_idf_map(bg_df, n_docs, self.params.epsilon)
        self.bigrams = dict(bg_postings_map)

    @classmethod
    def from_processed(cls, processed_dir=PROCESSED, params=None):
        tables = load_corpus_tables(processed_dir)
        return cls(
            tables["songs"],
            tables["lyrics"],
            tables["lines"],
            tables["words"],
            params=params,
        )

    @property
    def size(self):
        return len(self.docs)

    def bigram_idf(self, df_count):
        raw = math.log((self.size - df_count + 0.5) / (df_count + 0.5))
        return round(float(raw if raw >= 0 else self.bigram_idf_floor), 8)

    def _matches_scope(self, doc, scope):
        if scope == "all" or not scope:
            return True
        if scope == "songs":
            return not doc["is_skit"]
        if scope == "skits":
            return doc["is_skit"]
        if scope == "tier1":
            return not doc["is_skit"] and doc["tier"] == 1
        if scope == "tier2":
            return not doc["is_skit"] and doc["tier"] == 2
        if scope == "tier3":
            return not doc["is_skit"] and doc["tier"] == 3
        raise ValueError(f"Unknown scope filter: {scope!r}")

    def _unigram_tf_weight(self, tf, doc_len, is_skit=False):
        k1, b = self.params.k1, self.params.b
        ref_avg = self.avgdl_skit if is_skit else self.avgdl
        denom = tf + k1 * (1.0 - b + b * doc_len / max(ref_avg, 1e-9))
        return (tf * (k1 + 1.0)) / (denom if denom > 0 else 1.0)

    def _bigram_tf_weight(self, tf, bg_doc_len, is_skit=False):
        k1, b = self.params.k1_bigram, self.params.b_bigram
        ref_avg = self.avgdl_bigram_skit if is_skit else self.avgdl_bigram
        denom = tf + k1 * (1.0 - b + b * bg_doc_len / max(ref_avg, 1e-9))
        return (tf * (k1 + 1.0)) / (denom if denom > 0 else 1.0)

    def search(self, query, top_k=10, scope="all", use_bigrams=True, normalize=True):
        """Score all tracks with Hybrid Unigram + Phrase Bigram BM25-Okapi."""
        if normalize:
            query_tokens, rewrites = normalize_query(query, self.aliases)
        else:
            from stan.ir.normalize import extract_raw_tokens, strip_token

            query_tokens = [
                tok for raw in extract_raw_tokens(query) if (tok := strip_token(raw))
            ]
            rewrites = []

        unique_terms = _unique_preserve_order(query_tokens)
        n_docs = self.size
        uni_scores = np.zeros(n_docs, dtype=np.float64)
        bi_scores = np.zeros(n_docs, dtype=np.float64)
        touched = set()

        # Per-term stats for explanation and line location
        query_tf_counts = Counter(query_tokens)
        term_doc_stats = {}
        for term in unique_terms:
            tid = self.term_to_id.get(term)
            if tid is None:
                continue
            idf = self.idf[tid]
            q_tf = query_tf_counts[term]
            by_doc = {}
            for di, tf, line_nums in self.postings[tid]:
                tf_w = self._unigram_tf_weight(tf, self.doc_lens[di], self.docs[di]["is_skit"])
                contrib = idf * tf_w * q_tf
                uni_scores[di] += contrib
                touched.add(di)
                by_doc[di] = {
                    "term": term,
                    "doc_tf": tf,
                    "query_tf": q_tf,
                    "bm25_tf_weight": tf_w,
                    "idf": idf,
                    "contribution": contrib,
                    "lines": line_nums,
                }
            term_doc_stats[term] = by_doc

        # Adjacent phrase bigrams
        bigram_doc_stats = {}
        unique_bigrams = []
        if use_bigrams and len(query_tokens) >= 2 and self.params.phrase_weight > 0:
            raw_bgs = [(query_tokens[i], query_tokens[i + 1]) for i in range(len(query_tokens) - 1)]
            bg_q_counts = Counter(raw_bgs)
            unique_bigrams = _unique_preserve_order(raw_bgs)
            lam = self.params.phrase_weight
            for u, v in unique_bigrams:
                u_id = self.term_to_id.get(u)
                v_id = self.term_to_id.get(v)
                if u_id is None or v_id is None:
                    continue
                key = f"{u_id},{v_id}"
                flat = self.bigrams.get(key)
                if not flat:
                    continue
                df_bi = len(flat) // 2
                idf_bi = self.bigram_idf(df_bi)
                q_tf = bg_q_counts[(u, v)]
                by_doc = {}
                for k in range(0, len(flat), 2):
                    di = flat[k]
                    tf = flat[k + 1]
                    tf_w = self._bigram_tf_weight(
                        tf, self.bigram_doc_lens[di], self.docs[di]["is_skit"]
                    )
                    contrib = lam * idf_bi * tf_w * q_tf
                    bi_scores[di] += contrib
                    touched.add(di)
                    by_doc[di] = {
                        "phrase": f"{u} {v}",
                        "u": u,
                        "v": v,
                        "doc_tf": tf,
                        "query_tf": q_tf,
                        "bm25_tf_weight": tf_w,
                        "idf": idf_bi,
                        "weight": lam,
                        "contribution": contrib,
                    }
                bigram_doc_stats[(u, v)] = by_doc

        total_scores = uni_scores + bi_scores
        eligible_touched = [
            di
            for di in touched
            if total_scores[di] > 0 and self._matches_scope(self.docs[di], scope)
        ]
        eligible_touched.sort(key=lambda di: (-total_scores[di], di))
        top_indices = eligible_touched[: max(1, top_k)]

        top_raw_scores = [total_scores[di] for di in top_indices]
        confidences = _scores_to_confidence(top_raw_scores)
        sorted_scope_scores = sorted(total_scores[di] for di in eligible_touched)

        results = []
        for rank, (di, conf) in enumerate(zip(top_indices, confidences, strict=True), start=1):
            doc = self.docs[di]
            term_rows = []
            missing_terms = []
            for term in unique_terms:
                stat = term_doc_stats.get(term, {}).get(di)
                if stat is not None:
                    term_rows.append(
                        {k: v for k, v in stat.items() if k != "lines"}
                    )
                else:
                    missing_terms.append(term)
            term_rows.sort(key=lambda r: (-r["idf"], -r["contribution"]))

            phrase_rows = []
            for bg in unique_bigrams:
                stat = bigram_doc_stats.get(bg, {}).get(di)
                if stat is not None:
                    phrase_rows.append(
                        {k: v for k, v in stat.items() if k not in ("u", "v")}
                    )
            phrase_rows.sort(key=lambda r: (-r["contribution"], -r["idf"]))

            locator = self._locate_best_line(
                di, unique_terms, unique_bigrams, term_doc_stats, bigram_doc_stats
            )
            results.append(
                {
                    "rank": rank,
                    "doc_index": di,
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "artist": doc["artist"],
                    "guests": doc["guests"],
                    "album": doc["album"],
                    "disc": doc["disc"],
                    "track": doc["track"],
                    "release_date": doc["release_date"],
                    "year": doc["year"],
                    "tier": doc["tier"],
                    "tier_label": doc["tier_label"],
                    "is_skit": doc["is_skit"],
                    "seconds": doc["seconds"],
                    "producers": doc["producers"],
                    "links": doc["links"],
                    "word_count": doc["word_count"],
                    "timed": doc["timed"],
                    "bm25_score": float(total_scores[di]),
                    "unigram_score": float(uni_scores[di]),
                    "phrase_score": float(bi_scores[di]),
                    "confidence": float(conf),
                    "score_percentile": _score_percentile(sorted_scope_scores, total_scores[di]),
                    "matched_terms": [r["term"] for r in term_rows],
                    "missing_terms": missing_terms,
                    "matched_phrases": [r["phrase"] for r in phrase_rows],
                    "term_rows": term_rows,
                    "phrase_rows": phrase_rows,
                    "best_line": locator,
                    "method": "BM25-Okapi + Phrase" if use_bigrams else "BM25-Okapi",
                }
            )

        scope_total = sum(1 for d in self.docs if self._matches_scope(d, scope))
        return {
            "query": query,
            "query_tokens": query_tokens,
            "unique_terms": unique_terms,
            "rewrites": rewrites,
            "scope": scope,
            "scope_docs": scope_total,
            "results": results,
        }

    def _locate_best_line(self, di, unique_terms, unique_bigrams, term_doc_stats, bigram_doc_stats):
        """Find the line number and timestamp with strongest IDF-weighted co-occurrence."""
        line_terms = defaultdict(list)
        line_uni_idf = defaultdict(float)
        for term in unique_terms:
            stat = term_doc_stats.get(term, {}).get(di)
            if stat is None:
                continue
            for ln in stat["lines"]:
                line_terms[ln].append(term)
                line_uni_idf[ln] += stat["idf"]

        if not line_uni_idf:
            return None

        line_bg_bonus = defaultdict(float)
        for u, v in unique_bigrams:
            bg_stat = bigram_doc_stats.get((u, v), {}).get(di)
            if bg_stat is None:
                continue
            u_lines = set(term_doc_stats.get(u, {}).get(di, {}).get("lines", ()))
            v_lines = set(term_doc_stats.get(v, {}).get(di, {}).get("lines", ()))
            same_lines = u_lines & v_lines
            if same_lines:
                for ln in same_lines:
                    line_bg_bonus[ln] += 1.5 * bg_stat["idf"]
            else:
                # Cross-line couplet join: u at end of line L, v at start of line L + 1
                for ln in u_lines:
                    if (ln + 1) in v_lines:
                        line_bg_bonus[ln] += 1.0 * bg_stat["idf"]

        best_ln = None
        best_score = -1.0
        for ln in sorted(line_uni_idf):
            neighbor_idf = line_uni_idf.get(ln - 1, 0.0) + line_uni_idf.get(ln + 1, 0.0)
            score = line_uni_idf[ln] + line_bg_bonus[ln] + 0.35 * neighbor_idf
            if score > best_score:
                best_score = score
                best_ln = ln

        meta = self._line_lookup[di].get(best_ln, [best_ln, 0, None])
        return {
            "line": int(meta[0]),
            "stanza": int(meta[1]),
            "start_sec": meta[2],
            "matched_on_line": line_terms[best_ln],
        }


def _scores_to_confidence(scores):
    if not scores:
        return []
    hi = max(scores)
    if all(abs(s - hi) < 1e-12 for s in scores):
        return [1.0 / len(scores)] * len(scores)
    exps = [math.exp(s - hi) for s in scores]
    denom = sum(exps) or 1.0
    return [val / denom for val in exps]


def _score_percentile(sorted_scores, score):
    if not sorted_scores:
        return 0.0
    # Upper-bound binary search matching `stanlyric.js`
    lo, hi = 0, len(sorted_scores)
    while lo < hi:
        mid = (lo + hi) // 2
        if sorted_scores[mid] <= score:
            lo = mid + 1
        else:
            hi = mid
    return (100.0 * lo) / len(sorted_scores)
