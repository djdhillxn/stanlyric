"""Reproducible retrieval evaluation across short, medium, and golden Stan queries."""

import math
import random
import re
from collections import Counter, defaultdict

import numpy as np

GOLDEN_QUERIES = (
    ("mom's spaghetti", "Lose Yourself"),
    ("ope there goes rabbit, he choked, he's mad, but he won't give up that easy", "Lose Yourself"),
    ("his palms are sweaty, knees weak, arms are heavy", "Lose Yourself"),
    ("dear slim, i wrote you, but you still ain't callin'", "Stan"),
    ("my tea's gone cold, i'm wondering why i got out of bed at all", "Stan"),
    ("hi kids, do you like violence?", "My Name Is"),
    ("will the real slim shady please stand up", "The Real Slim Shady"),
    ("two trailer park girls go round the outside", "Without Me"),
    ("i'm sorry mama, i never meant to hurt you", "Cleanin' Out My Closet"),
    ("my salsa makes all the pretty girls want to dance", "My Band"),
    ("now this looks like a job for me", "Without Me"),
    ("meet grady, a twenty nine year old construction worker", "Guilty Conscience"),
    ("i never meant to give you mushrooms girl", "My Fault"),
    ("abra-abracadabra, and for my last trick", "Houdini"),
    ("uh, summa-lumma, dooma-lumma, you assumin' i'm a human", "Rap God"),
    ("nowadays everybody wanna talk like they got somethin' to say", "Forgot About Dre"),
)


def _legacy_tokenize(text):
    cleaned = str(text or "").lower().replace("\u2019", "").replace("'", "")
    cleaned = re.sub(r"[^a-z0-9\s]+", " ", cleaned)
    return cleaned.split()


class _LegacyRawBM25:
    """Baseline unigram BM25 over raw surface lyrics (no slang map, no bigrams)."""

    def __init__(self, doc_ids, raw_texts, k1=1.5, b=0.75, epsilon=0.25):
        self.doc_ids = list(doc_ids)
        self.k1 = k1
        self.b = b
        tokenized = [_legacy_tokenize(t) for t in raw_texts]
        self.doc_lens = [len(d) for d in tokenized]
        n_docs = len(tokenized)
        self.avgdl = sum(self.doc_lens) / max(n_docs, 1)

        tfs = [Counter(d) for d in tokenized]
        df = Counter()
        for c in tfs:
            for term in c:
                df[term] += 1

        idf = {}
        idf_sum = 0.0
        negs = []
        for term, freq in df.items():
            val = math.log((n_docs - freq + 0.5) / (freq + 0.5))
            idf[term] = val
            idf_sum += val
            if val < 0:
                negs.append(term)
        floor = epsilon * (idf_sum / max(len(idf), 1))
        for term in negs:
            idf[term] = floor
        self.idf = idf

        postings = defaultdict(list)
        for di, c in enumerate(tfs):
            for term, tf in c.items():
                postings[term].append((di, tf))
        self.postings = dict(postings)
        self.tokenized = tokenized

    def rank_of(self, query_tokens, target_doc_id):
        scores = np.zeros(len(self.doc_ids), dtype=np.float64)
        for term in query_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for di, tf in self.postings[term]:
                denom = tf + self.k1 * (1.0 - self.b + self.b * self.doc_lens[di] / self.avgdl)
                scores[di] += idf * (tf * (self.k1 + 1.0)) / denom
        target_idx = self.doc_ids.index(target_doc_id)
        target_score = scores[target_idx]
        if target_score <= 0:
            return None
        rank = int(np.sum(scores > target_score)) + 1
        return rank


def _summarize_ranks(ranks):
    n = len(ranks)
    if n == 0:
        return {}

    def hit(k):
        return round(sum(1 for r in ranks if r is not None and r <= k) / n, 4)

    mrr10 = sum(1.0 / r for r in ranks if r is not None and r <= 10) / n
    ndcg10 = sum(1.0 / math.log2(r + 1.0) for r in ranks if r is not None and r <= 10) / n
    return {
        "n_queries": n,
        "hit@1": hit(1),
        "hit@3": hit(3),
        "hit@5": hit(5),
        "hit@10": hit(10),
        "mrr@10": round(mrr10, 4),
        "ndcg@10": round(ndcg10, 4),
    }


def run_benchmarks(index, lines_df, seed=42):
    """Benchmark Legacy Raw Unigram vs Slang-Normalized Unigram vs Hybrid Phrase BM25."""
    song_docs = [doc for doc in index.docs if not doc["is_skit"]]
    song_ids = [doc["doc_id"] for doc in song_docs]

    lines_grouped = (
        lines_df.sort_values(["song_id", "line"])
        .groupby("song_id")["text"]
        .agg("\n".join)
        .to_dict()
    )
    raw_texts = [lines_grouped.get(sid, "") for sid in song_ids]
    legacy = _LegacyRawBM25(song_ids, raw_texts)

    suites = {}
    for suite_key, min_len, max_len, label in (
        ("short_3_5", 3, 5, "Short lyric fragments (3-5 words)"),
        ("medium_5_12", 5, 12, "Medium lyric fragments (5-12 words)"),
    ):
        rng = random.Random(seed)
        ranks_legacy, ranks_uni, ranks_hybrid = [], [], []
        for sid, raw_tokens in zip(song_ids, legacy.tokenized, strict=True):
            if len(raw_tokens) < max_len:
                continue
            span = rng.randint(min_len, max_len)
            start = rng.randint(0, len(raw_tokens) - span)
            frag = raw_tokens[start : start + span]
            # Simulate a fan typing standard English spelling for slang/g-drops.
            fan_words = [index.aliases.get(tok, tok) for tok in frag]
            fan_query = " ".join(fan_words)

            ranks_legacy.append(legacy.rank_of(_legacy_tokenize(fan_query), sid))
            ranks_uni.append(_find_rank(index, fan_query, sid, use_bigrams=False))
            ranks_hybrid.append(_find_rank(index, fan_query, sid, use_bigrams=True))

        suites[suite_key] = {
            "label": label,
            "legacy_unigram": _summarize_ranks(ranks_legacy),
            "slang_unigram": _summarize_ranks(ranks_uni),
            "hybrid_phrase_bm25": _summarize_ranks(ranks_hybrid),
        }

    # Golden fan queries
    title_to_ids = defaultdict(list)
    for doc in song_docs:
        title_to_ids[doc["title"].lower()].append(doc["doc_id"])

    golden_rows = []
    golden_ranks = []
    for query, expected_title in GOLDEN_QUERIES:
        valid_ids = set(title_to_ids.get(expected_title.lower(), ()))
        if not valid_ids:
            continue
        res = index.search(query, top_k=10, scope="songs", use_bigrams=True)["results"]
        rank = next((r["rank"] for r in res if r["doc_id"] in valid_ids), None)
        golden_ranks.append(rank)
        top = res[0] if res else None
        golden_rows.append(
            {
                "query": query,
                "expected_title": expected_title,
                "rank": rank,
                "top_title": top["title"] if top else "",
                "top_score": round(top["bm25_score"], 3) if top else 0.0,
                "phrase_score": round(top["phrase_score"], 3) if top else 0.0,
            }
        )

    suites["golden_stans"] = {
        "label": "Curated iconic Stan queries",
        "hybrid_phrase_bm25": _summarize_ranks(golden_ranks),
        "examples": golden_rows,
    }
    return suites


def _find_rank(index, query, target_doc_id, use_bigrams):
    res = index.search(query, top_k=index.size, scope="songs", use_bigrams=use_bigrams)["results"]
    for row in res:
        if row["doc_id"] == target_doc_id:
            return row["rank"]
    return None
