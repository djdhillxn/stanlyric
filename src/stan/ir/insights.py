"""Predictive power, signature phrases, self-callback echoes, and album vocabulary lift."""

import math
import re
from collections import Counter, defaultdict

import pandas as pd

from stan.ir.normalize import strip_token

# Public showcase chips avoid slurs and filler function words while keeping the search
# index itself 100% uncensored for exact lyric retrieval.
DISPLAY_BLOCKLIST = frozenset(
    {
        "nigger",
        "niggers",
        "nigga",
        "niggas",
        "niggaz",
        "faggot",
        "faggots",
        "fag",
        "fags",
        "retarded",
        "retard",
        "dyke",
        "tranny",
        "spic",
        "chink",
        "kike",
    "honky",
    "erra",
    "rana",
    "chubba",
    "twizzie",
    "crackalatin",
    "diggy",
    "womp",
    "hehe",
    "haha",
    "whoops",
    "weedll",
    }
)

STOPWORDS = frozenset(
    (
        "a about above after again against aint all almost also always am an and another any "
        "are arent around as ask at away back be because been before being below between both "
        "but by call came can cant come could couldnt day did didnt do does doesnt doing done "
        "dont down each even ever every everybody everyone everything feel find first for from "
        "gave get gets getting give given go goes going gonna good got gotta had has hasnt have "
        "havent having he hed hell her here heres hers herself him himself his how however i id "
        "if ill im ima into is isnt it its itself just keep know like littlell look looking "
        "made make makes making man many may me mean might mine more most much must my myself "
        "never new next no nobody none nor not nothing now of off often oh okay old on once one "
        "only onto or other our ours ourselves out over own part people put really right said "
        "same saw say saying says see seen she shed shell should shouldnt show side since so "
        "some somebody someone something sometime still such take taken taking tell than that "
        "thats the their theirs them themselves then there theres these they theyd theyll theyre "
        "theyve thing things think thinking this those though thought through till time to "
        "today together too took toward try trying turn two under until up upon us use used "
        "very want wanted wants was wasnt way we wed well were what whatever whats when where "
        "wheres whether which while who whoever whole whom whose whos why will with within "
        "without wont would wouldnt ya yall yeah year years yo you youd youll your youre yours "
        "yourself yourselves"
    ).split()
)

ICONIC_PHRASE_CANDIDATES = (
    ("moms", "spaghetti", "Lose Yourself"),
    ("palms", "are", "Lose Yourself"),
    ("knees", "weak", "Lose Yourself"),
    ("dear", "slim", "Stan"),
    ("teas", "gone", "Stan"),
    ("real", "slim", "The Real Slim Shady"),
    ("please", "stand", "The Real Slim Shady"),
    ("trailer", "park", "Without Me"),
    ("sorry", "mama", "Cleanin' Out My Closet"),
    ("my", "salsa", "My Band"),
    ("purple", "pills", "Purple Pills"),
    ("guilty", "conscience", "Guilty Conscience"),
    ("toy", "soldiers", "Like Toy Soldiers"),
    ("mocking", "bird", "Mockingbird"),
    ("rap", "god", "Rap God"),
    ("cleaning", "out", "Cleanin' Out My Closet"),
    ("eight", "mile", "8 Mile"),
    ("slim", "shady", None),
)

UNIVERSE_TERMS = (
    ("shady", "Persona"),
    ("slim", "Persona"),
    ("marshall", "Persona"),
    ("eminem", "Persona"),
    ("dre", "Mentor / Producer"),
    ("detroit", "Home"),
    ("kim", "Family"),
    ("hailie", "Family"),
    ("stan", "Character"),
    ("rabbit", "8 Mile Alter Ego"),
    ("spaghetti", "Meme / Lyric Noun"),
    ("salsa", "Single-Song Gag"),
)


def _title_stems(title):
    words = re.sub(r"[^a-z0-9\s]+", " ", str(title or "").lower()).split()
    return {w for w in words if len(w) >= 3}


def _matches_title(term, stems):
    if term in stems:
        return True
    return any(
        len(s) >= 4 and (term.startswith(s) or s.startswith(term))
        for s in stems
    )


def _entropy_bits(weights):
    total = sum(weights)
    if total <= 0:
        return 0.0
    ent = 0.0
    for w in weights:
        if w > 0:
            p = w / total
            ent -= p * math.log2(p)
    return ent


def build_ir_insights(index, songs_df, lines_df, words_df):
    """Compute all signature word, phrase synergy, cross-era echo, and album lift tables."""
    song_docs = [doc for doc in index.docs if not doc["is_skit"]]
    n_songs = len(song_docs)
    max_bits = math.log2(max(n_songs, 2))
    song_id_to_pos = {doc["doc_id"]: pos for pos, doc in enumerate(song_docs)}

    # Build clean non-adlib, non-guessed token stream with repeated-line flags
    rep_lookup = {
        (row.song_id, int(row.line)): bool(row.repeated)
        for row in lines_df.itertuples(index=False)
    }

    full_tfs = [Counter() for _ in range(n_songs)]
    unique_line_tfs = [Counter() for _ in range(n_songs)]
    song_streams = [[] for _ in range(n_songs)]

    sorted_words = words_df.sort_values(["song_id", "line", "word"])
    for row in sorted_words.itertuples(index=False):
        pos = song_id_to_pos.get(row.song_id)
        if pos is None:
            continue
        if bool(row.ad_lib):
            continue
        is_guessed = bool(row.guessed) if pd.notna(row.guessed) else False
        is_rep = rep_lookup.get((row.song_id, int(row.line)), False)
        for part in str(row.spelling or "").split():
            tok = strip_token(part)
            if not tok:
                continue
            song_streams[pos].append((tok, is_guessed, is_rep))
            if not is_guessed:
                full_tfs[pos][tok] += 1
                if not is_rep:
                    unique_line_tfs[pos][tok] += 1

    df_songs = Counter()
    for c in full_tfs:
        for tok in c:
            df_songs[tok] += 1

    dls = [max(sum(c.values()), 1) for c in full_tfs]
    avgdl = sum(dls) / max(n_songs, 1)

    def uni_bm25(tok, pos):
        tf = full_tfs[pos][tok]
        if tf == 0:
            return 0.0
        df = df_songs[tok]
        idf = max(math.log((n_songs - df + 0.5) / (df + 0.5)), 0.05)
        tf_w = (tf * 2.5) / (tf + 1.5 * (0.25 + 0.75 * dls[pos] / avgdl))
        return idf * tf_w

    # 1. One-Word Song Pinpointers (Tier 1 & 2 Eminem-led songs prioritized, non-title)
    pinpoint_candidates = []
    for pos, doc in enumerate(song_docs):
        if doc["tier"] not in (1, 2):
            continue
        stems = _title_stems(doc["title"])
        for tok, tf in full_tfs[pos].items():
            utf = unique_line_tfs[pos][tok]
            if (
                len(tok) < 4
                or not tok.isalpha()
                or tok in STOPWORDS
                or tok in DISPLAY_BLOCKLIST
                or df_songs[tok] > 3
                or utf < 3
                or _matches_title(tok, stems)
            ):
                continue
            weights = [uni_bm25(tok, j) for j in range(n_songs) if full_tfs[j][tok] > 0]
            my_w = uni_bm25(tok, pos)
            spec = my_w / sum(weights)
            if spec < 0.72:
                continue
            ig = max_bits - _entropy_bits(weights)
            salience = utf * ig * spec
            pinpoint_candidates.append(
                (
                    salience,
                    {
                        "word": tok,
                        "query": tok,
                        "doc_id": doc["doc_id"],
                        "title": doc["title"],
                        "album": doc["album"] or doc["artist"],
                        "year": doc["year"],
                        "tier": doc["tier"],
                        "tier_label": doc["tier_label"],
                        "tf": int(tf),
                        "unique_line_tf": int(utf),
                        "df": int(df_songs[tok]),
                        "specificity": round(spec, 3),
                        "info_gain_bits": round(ig, 2),
                    },
                )
            )

    pinpoint_candidates.sort(key=lambda item: (-item[0], item[1]["word"]))
    pinpoint_words = []
    seen_pinpoint_songs = set()
    for _, entry in pinpoint_candidates:
        if entry["doc_id"] in seen_pinpoint_songs:
            continue
        seen_pinpoint_songs.add(entry["doc_id"])
        pinpoint_words.append(entry)
        if len(pinpoint_words) >= 24:
            break

    # Build song-level bigram statistics across all 429 songs
    bg_tfs = [Counter() for _ in range(n_songs)]
    bg_utfs = [Counter() for _ in range(n_songs)]
    for pos, stream in enumerate(song_streams):
        for k in range(len(stream) - 1):
            u, u_g, u_r = stream[k]
            v, v_g, v_r = stream[k + 1]
            if u_g or v_g or u in DISPLAY_BLOCKLIST or v in DISPLAY_BLOCKLIST:
                continue
            bg_tfs[pos][(u, v)] += 1
            if not (u_r and v_r):
                bg_utfs[pos][(u, v)] += 1

    bg_df = Counter()
    for c in bg_tfs:
        for bg in c:
            bg_df[bg] += 1

    def word_ig(tok):
        df = df_songs[tok]
        if df == 0:
            return 0.0
        weights = [uni_bm25(tok, j) for j in range(n_songs) if full_tfs[j][tok] > 0]
        return max_bits - _entropy_bits(weights)

    def bg_ig_and_top(bg):
        df = bg_df[bg]
        if df == 0:
            return 0.0, None, 0.0
        idf = max(math.log((n_songs - df + 0.5) / (df + 0.5)), 0.05)
        scored = []
        for j in range(n_songs):
            tf = bg_tfs[j][bg]
            if tf > 0:
                w = idf * (tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * dls[j] / avgdl))
                scored.append((w, j))
        scored.sort(reverse=True)
        weights = [w for w, _ in scored]
        top_w, top_pos = scored[0]
        return max_bits - _entropy_bits(weights), top_pos, top_w / sum(weights)

    # 2. Signature Two-Word Phrases (Bigram Synergy: individual words common, phrase locks song)
    phrase_map = {}
    for u, v, _ in ICONIC_PHRASE_CANDIDATES:
        bg = (u, v)
        if bg_df[bg] == 0 or bg_df[bg] > 5:
            continue
        ig_bg, top_pos, spec = bg_ig_and_top(bg)
        if top_pos is None:
            continue
        doc = song_docs[top_pos]
        synergy = ig_bg - max(word_ig(u), word_ig(v))
        phrase_map[bg] = {
            "phrase": f"{u} {v}",
            "query": f"{u} {v}",
            "u": u,
            "v": v,
            "u_df": int(df_songs[u]),
            "v_df": int(df_songs[v]),
            "phrase_df": int(bg_df[bg]),
            "tf_in_top": int(bg_tfs[top_pos][bg]),
            "doc_id": doc["doc_id"],
            "title": doc["title"],
            "album": doc["album"] or doc["artist"],
            "year": doc["year"],
            "specificity": round(spec, 3),
            "info_gain_bits": round(ig_bg, 2),
            "synergy_bits": round(max(synergy, 0.0), 2),
            "curated": True,
        }

    # Automatically mine high-synergy non-stopword-only bigrams across Eminem's catalog
    auto_phrases = []
    for bg, df in bg_df.items():
        if bg in phrase_map or df > 2:
            continue
        u, v = bg
        if (
            len(u) < 3
            or len(v) < 3
            or not (u.isalpha() and v.isalpha())
            or (u in STOPWORDS and v in STOPWORDS)
            or df_songs[u] < 5
            or df_songs[v] < 5
        ):
            continue
        ig_bg, top_pos, spec = bg_ig_and_top(bg)
        if top_pos is None or spec < 0.75:
            continue
        doc = song_docs[top_pos]
        if doc["tier"] not in (1, 2):
            continue
        stems = _title_stems(doc["title"])
        if _matches_title(u, stems) and _matches_title(v, stems):
            continue
        tf_top = bg_tfs[top_pos][bg]
        if tf_top < 2:
            continue
        synergy = ig_bg - max(word_ig(u), word_ig(v))
        if synergy < 1.2:
            continue
        auto_phrases.append(
            (
                synergy * math.log2(tf_top + 1),
                {
                    "phrase": f"{u} {v}",
                    "query": f"{u} {v}",
                    "u": u,
                    "v": v,
                    "u_df": int(df_songs[u]),
                    "v_df": int(df_songs[v]),
                    "phrase_df": int(df),
                    "tf_in_top": int(tf_top),
                    "doc_id": doc["doc_id"],
                    "title": doc["title"],
                    "album": doc["album"] or doc["artist"],
                    "year": doc["year"],
                    "specificity": round(spec, 3),
                    "info_gain_bits": round(ig_bg, 2),
                    "synergy_bits": round(synergy, 2),
                    "curated": False,
                },
            )
        )

    auto_phrases.sort(key=lambda item: (-item[0], item[1]["phrase"]))
    signature_phrases = list(phrase_map.values())
    seen_phrase_titles = {p["title"] for p in signature_phrases}
    for _, entry in auto_phrases:
        if entry["title"] in seen_phrase_titles and len(signature_phrases) >= 14:
            continue
        seen_phrase_titles.add(entry["title"])
        signature_phrases.append(entry)
        if len(signature_phrases) >= 20:
            break

    # Put "moms spaghetti" first as the flagship example!
    signature_phrases.sort(
        key=lambda p: (
            0 if p["phrase"] == "moms spaghetti" else (1 if p["curated"] else 2),
            -p["synergy_bits"],
            -p["info_gain_bits"],
        )
    )

    # 3. Cross-Era Self-Callbacks & Lyrical Echoes
    cross_era_echoes = _build_cross_era_echoes(song_docs, full_tfs, df_songs, bg_tfs, bg_df)

    # 4. Studio Album Distinctive Vocabulary (Binary song-incidence smoothed log-odds lift)
    album_signatures = _build_album_signatures(song_docs, full_tfs, df_songs)

    # 5. Single-Artist IDF Baseline Shift
    idf_shift = []
    for term, role in UNIVERSE_TERMS:
        df = int(df_songs[term])
        idf = round(math.log((n_songs - df + 0.5) / (df + 0.5)), 3) if df else None
        pct = round(100.0 * df / max(n_songs, 1), 1)
        idf_shift.append(
            {
                "term": term,
                "role": role,
                "df_songs": df,
                "pct_songs": pct,
                "eminem_idf": idf,
            }
        )

    return {
        "corpus_summary": {
            "total_catalog_tracks": int(len(songs_df)),
            "indexed_tracks": int(index.size),
            "indexed_songs": int(n_songs),
            "indexed_skits": int(index.size - n_songs),
            "vocabulary_size": int(len(index.vocab)),
            "bigram_count": int(len(index.bigrams)),
            "avg_song_tokens": round(avgdl, 1),
            "max_entropy_bits": round(max_bits, 2),
            "year_min": min((d["year"] for d in song_docs if d["year"]), default=1996),
            "year_max": max((d["year"] for d in song_docs if d["year"]), default=2026),
        },
        "idf_shift": idf_shift,
        "pinpoint_words": pinpoint_words,
        "signature_phrases": signature_phrases,
        "cross_era_echoes": cross_era_echoes,
        "album_signatures": album_signatures,
    }


def _build_cross_era_echoes(song_docs, full_tfs, df_songs, bg_tfs, bg_df):
    """Curated + mined lyrical callbacks spanning multiple years across Eminem's career."""
    featured_queries = [
        (
            "guess whos back",
            "guess who's back",
            "2002 anthem intro interpolated 22 years later on The Death of Slim Shady",
        ),
        (
            "spaghetti",
            "spaghetti",
            "From Lose Yourself (2002) to self-aware punchlines across two decades",
        ),
        (
            "shadys back",
            "shady's back",
            "Slim Shady's recurring return motif across studio eras",
        ),
        (
            "dada",
            "dada",
            "Slim Shady EP's Just the Two of Us (1997) reworked into '97 Bonnie & Clyde (1999)",
        ),
        (
            "dear slim",
            "dear slim",
            "Stan's fan-letter opening and its later sequel/callback echoes",
        ),
        (
            "marshall mathers",
            "marshall mathers",
            "Explicit self-naming when dropping the cartoon mask across albums",
        ),
        (
            "ken kaniff",
            "ken kaniff",
            "Recurring Connecticut character callback across albums and skits",
        ),
        (
            "dr dre",
            "dr. dre",
            "Thirty years of mentor shout-outs, jokes, and aftermath callbacks",
        ),
    ]

    echoes = []
    for norm_q, display_q, note in featured_queries:
        parts = norm_q.split()
        matches = []
        for pos, doc in enumerate(song_docs):
            if len(parts) == 1:
                tf = full_tfs[pos][parts[0]]
            elif len(parts) == 2:
                tf = bg_tfs[pos][(parts[0], parts[1])]
            else:
                tf = min(bg_tfs[pos][(parts[0], parts[1])], bg_tfs[pos][(parts[1], parts[2])])
            if tf > 0:
                row = (doc["year"] or 9999, -tf, doc["title"], doc["album"], doc["year"], int(tf))
                matches.append(row)

        if len(matches) < 2:
            continue
        matches.sort()
        years = [m[4] for m in matches if m[4]]
        span = (max(years) - min(years)) if len(years) >= 2 else 0
        echoes.append(
            {
                "query": display_q,
                "note": note,
                "song_count": len(matches),
                "year_span": int(span),
                "first_year": min(years) if years else None,
                "latest_year": max(years) if years else None,
                "songs": [
                    {"title": m[2], "album": m[3], "year": m[4], "tf": m[5]}
                    for m in matches[:12]
                ],
            }
        )
    return echoes


def _build_album_signatures(song_docs, full_tfs, df_songs):
    """Distinctive words for each studio album by binary song-incidence lift."""
    by_album = defaultdict(list)
    for pos, doc in enumerate(song_docs):
        if doc["tier"] == 1 and doc["album"]:
            by_album[doc["album"]].append(pos)

    n_songs = len(song_docs)
    albums_out = []
    for album, positions in by_album.items():
        m = len(positions)
        if m < 5:
            continue
        years = [song_docs[p]["year"] for p in positions if song_docs[p]["year"]]
        year = Counter(years).most_common(1)[0][0] if years else None
        avg_words = round(sum(song_docs[p]["word_count"] for p in positions) / m, 0)

        album_df = Counter()
        album_tf = Counter()
        for p in positions:
            for tok, tf in full_tfs[p].items():
                if (
                    len(tok) >= 4
                    and tok.isalpha()
                    and tok not in STOPWORDS
                    and tok not in DISPLAY_BLOCKLIST
                ):
                    album_df[tok] += 1
                    album_tf[tok] += tf

        scored_terms = []
        min_album_df = 2 if m >= 8 else 1
        for tok, a_df in album_df.items():
            if a_df < min_album_df:
                continue
            other_df = df_songs[tok] - a_df
            # Smoothed log-odds of song incidence on this album vs rest of catalog
            p_in = (a_df + 0.5) / (m + 1.0)
            p_out = (other_df + 0.5) / (n_songs - m + 1.0)
            lift = math.log2(p_in / p_out)
            score = lift * math.sqrt(a_df)
            if lift > 0.8:
                scored_terms.append(
                    (
                        score,
                        {
                            "word": tok,
                            "album_songs": int(a_df),
                            "catalog_songs": int(df_songs[tok]),
                            "album_tf": int(album_tf[tok]),
                            "lift_bits": round(lift, 2),
                        },
                    )
                )

        scored_terms.sort(key=lambda item: (-item[0], item[1]["word"]))
        albums_out.append(
            {
                "album": album,
                "year": year,
                "songs": m,
                "avg_words": int(avg_words),
                "terms": [entry for _, entry in scored_terms[:8]],
            }
        )

    albums_out.sort(key=lambda a: (a["year"] or 9999, a["album"]))
    return albums_out
