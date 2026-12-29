"""Finds the songs that a few remembered words are most likely from.

This works like the script on the portfolio page, and on the same index. The score is BM25: a word
counts for more if few songs have it, and if this song uses it a lot for its length. Two words that
stand side by side in both the query and the song count again, as if the pair were a word.
"""

from collections import Counter, defaultdict
from itertools import batched, pairwise

from stan.ir.index import K1, B, rarity
from stan.ir.spelling import tokens

SCOPES = {
    "songs": lambda song: not song["is_skit"],
    "tier1": lambda song: not song["is_skit"] and song["tier"] == 1,
    "tier2": lambda song: not song["is_skit"] and song["tier"] == 2,
    "tier3": lambda song: not song["is_skit"] and song["tier"] == 3,
    "skits": lambda song: song["is_skit"],
    "all": lambda song: True,
}


class Search:
    """A search over an index from `build_index`."""

    def __init__(self, index):
        self.index = index
        self.songs = index["docs"]
        self.word_id = {word: id for id, word in enumerate(index["vocab"])}
        self.places = [
            {song: (uses, set(blocks)) for song, uses, blocks in found}
            for found in index["postings"]
        ]

    def rank(self, query, scope="songs"):
        """(song number, score) for every song that shares a word with the query, best first."""
        scores = defaultdict(float)
        for term, times in Counter(self._read(query)).items():
            weight, found = self._look_up(term)
            for song, (uses, _) in found.items():
                usual = self.index["avgdl_skit" if self.songs[song]["is_skit"] else "avgdl"]
                length = self.index["doc_lens"][song] / usual
                # The more often a song has it, the less each further time adds.
                often = uses * (K1 + 1) / (uses + K1 * (1 - B + B * length))
                scores[song] += weight * often * times
        inside = [row for row in scores.items() if SCOPES[scope](self.songs[row[0]])]
        return sorted(inside, key=lambda row: (-row[1], row[0]))

    def locate(self, query, song):
        """The block of lines that has the most of the query: first line, stanza, start, last."""
        scores = Counter()
        for term in dict.fromkeys(self._read(query)):
            weight, found = self._look_up(term)
            for block in found[song][1] if song in found else ():
                scores[block] += weight
        best = max(sorted(scores), key=scores.get, default=None)
        return next((block for block in self.songs[song]["lines"] if block[0] == best), None)

    def _read(self, query):
        """The words of a query and its pairs of neighbors, each as a tuple of word numbers."""
        words = [self.word_id.get(word) for word in tokens(query, self.index["aliases"])]
        return [*zip(words), *pairwise(words)]

    def _look_up(self, term):
        """What a word or pair weighs, and how often and in which blocks each song has it."""
        if None in term:  # no song has this word
            return 0, {}
        if len(term) == 1:
            return self.index["idf"][term[0]], self.places[term[0]]
        songs_with, *uses = self.index["bigrams"].get("{},{}".format(*term), [len(self.songs)])
        one, other = (self.places[id] for id in term)
        found = {song: (n, one[song][1] & other[song][1]) for song, n in batched(uses, 2)}
        return rarity(songs_with, len(self.songs)), found
