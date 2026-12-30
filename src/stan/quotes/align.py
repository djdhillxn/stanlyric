"""Finds the passage that two songs share, the way biologists find a gene that two animals share.

A song is a list of words. The passage is a chain of words that both songs have in the same order.
The chain may skip or change a few, so a line still counts when he twists it. A shared word is worth
more the rarer it is, and every skipped word costs a little. Without the limit on how many words in
a row a chain can skip, this would be the method of Smith and Waterman (1981).
"""

from collections import Counter
from itertools import chain

import numpy as np
from numba import njit, prange

ENOUGH = 50  # bits. Two songs share something if their best passage is worth this much
COST = 4  # bits, for every word that is skipped or changed
REACH = ENOUGH // COST  # words. Skipping more costs so much that both halves would do on their own


class Texts:
    """Some texts as numbers, and how many bits each word is worth.

    `usual` are the texts that say how rare a word is. One that they lack counts as used once.
    """

    def __init__(self, texts, usual):
        uses = Counter(chain.from_iterable(usual))
        numbers = {word: n for n, word in enumerate(dict.fromkeys(chain.from_iterable(texts)))}
        share = np.array([max(uses[word], 1) for word in numbers]) / uses.total()
        self.bits = -np.log2(share)
        self.words = np.array([numbers[word] for text in texts for word in text])
        self.starts = np.cumsum([0, *map(len, texts)])

    def score(self, pairs):
        """How many bits the best shared passage of each pair of texts is worth."""
        return _score(self.words, self.starts, self.bits, np.array(pairs))

    def trace(self, one, other):
        """Where the words of the best shared passage are, in both texts."""
        texts = [self.words[self.starts[n] : self.starts[n + 1]] for n in (one, other)]
        places, worth, before = _chain(*texts, self.bits)
        passage, at = [], int(worth.argmax())
        while at >= 0:
            passage.append(tuple(places[at].tolist()))
            at = before[at]
        return passage[::-1]


@njit(cache=True)
def _chain(one, other, bits):
    """The words that two texts share, each with the best chain that ends there.

    That is what the chain is worth, and which shared word comes before this one, or -1.
    """
    places = np.argwhere(one.reshape(-1, 1) == other)
    worth, before = np.zeros(len(places)), np.full(len(places), -1)
    for n, (i, j) in enumerate(places):
        for k in range(n - 1, -1, -1):
            far, wide = i - places[k, 0], j - places[k, 1]
            if far > REACH:
                break
            gain = worth[k] - COST * (max(far, wide) - 1)
            if min(far, wide) > 0 and wide <= REACH and gain > worth[n]:
                worth[n], before[n] = gain, k
        worth[n] += bits[one[i]]
    return places, worth, before


@njit(parallel=True, cache=True)
def _score(words, starts, bits, pairs):
    best = np.zeros(len(pairs))
    for n in prange(len(pairs)):
        one, other = pairs[n]
        texts = words[starts[one] : starts[one + 1]], words[starts[other] : starts[other + 1]]
        for worth in _chain(*texts, bits)[1]:
            best[n] = max(best[n], worth)
    return best
