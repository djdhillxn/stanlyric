"""Finds the words and phrases that give a song away, for the cards below the search on the page.

How much a word gives away is counted in bits. To name one song out of all of them takes
log2(songs) bits. A word that only one song has gives all of these, and a word that every song uses
equally often gives none.
"""

import math
import re

import pandas as pd

from stan.ir.index import FAMOUS, split_words

# Names and things from his world, to show how little some of them give away.
ROLES = {
    "shady": "Persona",
    "slim": "Persona",
    "marshall": "Persona",
    "eminem": "Persona",
    "dre": "Mentor / Producer",
    "detroit": "Home",
    "kim": "Family",
    "hailie": "Family",
    "stan": "Character",
    "rabbit": "8 Mile Alter Ego",
    "spaghetti": "Meme / Lyric Noun",
    "salsa": "Single-Song Gag",
}
# Phrases that come back years later, with a note for the page.
ECHOES = {
    "guess whos back": "The 2002 anthem's opening, brought back on The Death of Slim Shady",
    "spaghetti": "From Lose Yourself (2002) to punchlines about the meme",
    "shadys back": "How Slim Shady announces his returns",
    "dada": "Just the Two of Us (1997), reworked into '97 Bonnie & Clyde (1999)",
    "marshall mathers": "His real name, for when he drops the mask",
    "ken kaniff": "The prank caller from Connecticut",
    "dr dre": "Shout-outs to the mentor who signed him",
}
# Slurs, and two sounds that aren't words. The search finds them, but the cards leave them out.
HIDDEN = re.compile(r"\b(?:nigg|fag|retard|dyke|trann|chink|kike|spics?\b|erra\b|rana\b)")


def build_insights(index, songs, lines, words, locked):
    """What the page's cards show. Comparing albums and years has to wait until `locked`."""
    songs = songs[~songs["is_skit"] & songs["song_id"].isin(words["song_id"].unique())]
    words = split_words(words, index["aliases"])[0]
    words = words[words["song_id"].isin(songs["song_id"]) & ~words["ad_lib"] & ~words["guessed"]]
    words = words.merge(lines[["song_id", "line", "repeated"]], on=["song_id", "line"])
    singles, pairs = _find_owners(words, songs), _find_owners(_pair_up(words), songs)
    insights = {
        "corpus_summary": {
            "indexed_songs": len(songs),
            "vocabulary_size": len(index["vocab"]),
            "max_entropy_bits": round(math.log2(len(songs)), 2),
        },
        "signature_phrases": _pick_phrases(pairs, singles, len(songs)),
        "pinpoint_words": _pick_words(singles),
        "idf_shift": _weigh_names(index, singles, len(songs)),
    }
    if locked:
        insights["album_signatures"] = _compare_albums(index, words, songs)
        insights["cross_era_echoes"] = _trace_echoes(words, songs)
    return insights


def _pair_up(words):
    """Words that stand side by side in a line, with each pair as if it were one word."""
    after = words.groupby(["song_id", "line"])[["token", "word"]].shift(-1)
    together = after["word"] - words["word"] <= 1  # no word was left out between them
    return words.assign(token=words["token"] + " " + after["token"])[together]


def _find_owners(words, songs):
    """For each word: the song that uses it most, and how surely it points to that song."""
    table = words.assign(new=~words["repeated"]).groupby(["token", "song_id"], as_index=False)
    table = table.agg(tf=("line", "size"), unique_line_tf=("new", "sum"))
    share = table["tf"] / table.groupby("token")["tf"].transform("sum")
    unsure = (share * share.map(math.log2)).groupby(table["token"]).transform("sum")
    table["specificity"] = share.round(3)
    table["info_gain_bits"] = (math.log2(len(songs)) + unsure).round(2)
    table["df"] = table.groupby("token")["song_id"].transform("size")
    table = table.sort_values("specificity", ascending=False, kind="stable")
    table = table.drop_duplicates("token")
    return table.merge(songs[["song_id", "title", "album", "year", "tier"]]).set_index("token")


def _pick(table):
    """Words that only one song has, in three lines or more. One for each of his own songs."""
    table = table[(table["df"] == 1) & (table["unique_line_tf"] > 2) & table["tier"].isin([1, 2])]
    fine = [
        not HIDDEN.search(word) and not _in_title(word, title)
        for word, title in table["title"].items()
    ]
    table = table.loc[fine].sort_values("unique_line_tf", ascending=False, kind="stable")
    return table.drop_duplicates("title")


def _in_title(words, title):
    """Whether any of the words starts like a word in the title."""
    title = re.sub(r"[^a-z0-9 ]", "", title.lower()).split()
    return any(word[:4] == other[:4] for word in words.split() for other in title)


def _pick_words(singles):
    singles = _pick(singles[singles.index.str.len() > 3])
    return _cards(singles.assign(word=singles.index), 18)


def _pick_phrases(pairs, singles, songs):
    """Phrases that fans know, then others made of words that say little on their own."""
    pairs = pairs.assign(phrase=pairs.index)
    pairs[["u", "v"]] = pairs["phrase"].str.split(" ", expand=True)
    alone = {word: singles.reindex(pairs[word]).set_index(pairs.index) for word in "uv"}
    pairs["u_df"], pairs["v_df"] = alone["u"]["df"], alone["v"]["df"]
    best = alone["u"]["info_gain_bits"].combine(alone["v"]["info_gain_bits"], max)
    pairs["synergy_bits"] = (pairs["info_gain_bits"] - best).round(2)

    famous = pairs.loc[[phrase for phrase in FAMOUS if phrase in pairs.index]]
    common = pairs[["u_df", "v_df"]].max(axis=1) > songs / 3
    others = pairs[~common & (pairs["synergy_bits"] > 2) & (pairs["u"] != pairs["v"])]
    others = _pick(others[~others["title"].isin(famous["title"])])
    return _cards(pd.concat([famous, others]), 16)


def _cards(table, shown):
    return table.drop(columns=["song_id", "tier"]).head(shown).to_dict("records")


def _weigh_names(index, singles, songs):
    """How many songs have each name, and how much it counts in the search."""
    weights = dict(zip(index["vocab"], index["idf"], strict=True))
    names = []
    for name, role in ROLES.items():
        have = int(singles["df"].get(name, 0))
        facts = {"df_songs": have, "pct_songs": round(100 * have / songs, 1)}
        names.append({"term": name, "role": role, **facts, "eminem_idf": weights.get(name)})
    return names


def _compare_albums(index, words, songs):
    """For each studio album, the words that more of its songs have than other songs do."""
    lengths = pd.Series(index["doc_lens"], [doc["doc_id"] for doc in index["docs"]])
    has = words.loc[words["token"].str.fullmatch("[a-z]{4,}"), ["song_id", "token"]]
    has = has[~has["token"].str.contains(HIDDEN)].drop_duplicates()
    everywhere = has["token"].value_counts()
    albums = []
    for album, on_it in songs[songs["tier"] == 1].groupby("album"):
        if len(on_it) < 5:
            continue
        here = has.loc[has["song_id"].isin(on_it["song_id"]), "token"].value_counts()
        here = here[here > 1]
        # How much more often its songs have a word, with half a song added so that none is zero.
        rate = (here + 0.5) / (len(on_it) + 1)
        elsewhere = (everywhere[here.index] - here + 0.5) / (len(songs) - len(on_it) + 1)
        lift = (rate / elsewhere).map(math.log2)
        terms = [
            {
                "word": word,
                "album_songs": int(here[word]),
                "catalog_songs": int(everywhere[word]),
                "lift_bits": round(lift[word], 2),
            }
            for word in (lift * here**0.5).nlargest(7).index
        ]
        facts = {"album": album, "year": int(on_it["year"].mode()[0]), "songs": len(on_it)}
        average = round(lengths[on_it["song_id"]].mean())
        albums.append(facts | {"avg_words": average, "terms": terms})
    return sorted(albums, key=lambda album: album["year"])


def _trace_echoes(words, songs):
    """The songs that have each phrase in one line, oldest first."""
    lines = " " + words.groupby(["song_id", "line"])["token"].agg(" ".join) + " "
    echoes = []
    for phrase, note in ECHOES.items():
        found = lines[lines.str.contains(f" {phrase} ", regex=False)].index.unique("song_id")
        found = songs[songs["song_id"].isin(found)].sort_values("year", kind="stable")
        if len(found) > 1:
            first, latest = int(found["year"].min()), int(found["year"].max())
            years = {"first_year": first, "latest_year": latest, "year_span": latest - first}
            facts = {"query": phrase, "note": note, "song_count": len(found), **years}
            echoes.append(facts | {"songs": found[["title", "year"]].head(12).to_dict("records")})
    return echoes
