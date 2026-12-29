"""Shared lyric query normalization for Python indexing and browser search.

Both the offline exporter and `stanlyric.js` apply the exact same rules so that
fan queries in standard English ("because", "running", "1999") and rap spellings
("'cause", "cuz", "runnin'", "'em" vs "Em") land on identical canonical tokens.
"""

import re
import unicodedata

from stan.corpus.words import SLANG, SMALL, TENS
from stan.text import plain

TOKEN_RE = re.compile(r"&|[A-Za-z0-9']+")


def strip_token(word):
    """Lowercase alphanumeric core of one canonical word."""
    return re.sub(r"[^a-z0-9]+", "", word.lower())


def number_words(digits):
    """A non-negative integer written out the way `stan.corpus.words` spells it."""
    n = int(digits)
    if digits[0] == "0" and n:
        return f"oh {number_words(digits[1:])}"
    if n < 20:
        return SMALL[n]
    if n < 100:
        return f"{TENS[n // 10 - 2]} {number_words(str(n % 10))}" if n % 10 else TENS[n // 10 - 2]
    size, unit = (1000, "thousand ") if n >= 10_000 or (n > 999 and n % 1000 < 10) else (100, "")
    first, rest = number_words(str(n // size)), n % size
    if not rest:
        return f"{first} {unit.strip() or 'hundred'}"
    oh = "oh " if not unit and rest < 10 else ""
    return f"{first} {unit}{oh}{number_words(str(rest))}"


def build_aliases(words_df=None):
    """Build a compact surface-form -> canonical-token map for Python and JS.

    Preserves case/apostrophe-sensitive entries from `slang.toml` (such as `"Em" -> "em"`
    versus `"'em" -> "them"` and `"yo'" -> "your"` versus `"yo" -> "yo"`), and adds
    unambiguous single-word normalizations observed in `words.parquet` (such as g-drops
    like `"callin" -> "calling"` and `"runnin" -> "running"`).
    """
    aliases = {}
    for usual, forms in SLANG["spellings"].items():
        canon = " ".join(filter(None, (strip_token(part) for part in usual.split())))
        if not canon:
            continue
        usual_clean = strip_token(usual)
        if usual_clean and usual_clean != canon:
            aliases[usual_clean] = canon
        for form in forms:
            if form != canon:
                aliases[form] = canon

    if words_df is not None and not words_df.empty:
        observed = {}
        subset = words_df
        if "ad_lib" in subset.columns:
            subset = subset[~subset["ad_lib"]]
        for text, spelling in zip(subset["text"], subset["spelling"], strict=False):
            if not isinstance(text, str) or not isinstance(spelling, str):
                continue
            parts = [strip_token(p) for p in spelling.split()]
            parts = [p for p in parts if p]
            if len(parts) != 1:
                continue
            canon = parts[0]
            ascii_text = (
                unicodedata.normalize("NFKD", plain(text)).encode("ascii", "ignore").decode()
            )
            core = re.sub(r"^[^\w']+|[^\w']+$", "", ascii_text)
            low_stripped = core.lower().strip("'")
            # Do not overwrite explicit case/apostrophe-sensitive entries in slang.toml.
            if (
                not low_stripped
                or low_stripped.isdigit()
                or low_stripped == canon
                or low_stripped in aliases
                or core in aliases
                or core.lower() in aliases
            ):
                continue
            counts = observed.setdefault(low_stripped, {})
            counts[canon] = counts.get(canon, 0) + 1

        for surf, counts in sorted(observed.items()):
            total = sum(counts.values())
            best_canon, best_count = max(counts.items(), key=lambda item: item[1])
            if best_count >= 2 and (best_count / total) >= 0.85:
                aliases[surf] = best_canon

    return dict(sorted(aliases.items()))


def extract_raw_tokens(text):
    """Extract raw ASCII word tokens while keeping case, `&`, and apostrophes intact."""
    if not text:
        return []
    cleaned = unicodedata.normalize("NFKD", plain(str(text))).encode("ascii", "ignore").decode()
    return [tok for tok in TOKEN_RE.findall(cleaned) if tok.strip("'")]


def normalize_one(raw_token, aliases):
    """Normalize one raw token into one or more canonical `[a-z0-9]+` tokens."""
    low = raw_token.lower()
    stripped = low.strip("'")

    for candidate in (raw_token, low, stripped):
        if candidate in aliases:
            return [t for t in aliases[candidate].split() if t]

    if stripped.isdigit() and len(stripped) <= 9:
        return [strip_token(part) for part in number_words(stripped).split() if strip_token(part)]

    if len(stripped) > 3 and stripped.endswith("in") and raw_token.endswith("'"):
        return [stripped + "g"]

    clean = strip_token(stripped)
    return [clean] if clean else []


def normalize_query(text, aliases):
    """Return canonical query tokens and a trace of non-trivial normalizations."""
    tokens = []
    rewrites = []
    seen_rewrites = set()
    for raw in extract_raw_tokens(text):
        mapped = normalize_one(raw, aliases)
        if not mapped:
            continue
        tokens.extend(mapped)
        joined = " ".join(mapped)
        trivial = strip_token(raw)
        if joined != trivial and (raw, joined) not in seen_rewrites:
            seen_rewrites.add((raw, joined))
            rewrites.append({"raw": raw, "normalized": joined})
    return tokens, rewrites


def canonical_spelling_tokens(spelling):
    """Turn a `words.parquet` `spelling` cell into canonical `[a-z0-9]+` tokens."""
    if not isinstance(spelling, str) or not spelling:
        return []
    return [tok for part in spelling.split() if (tok := strip_token(part))]
