"""Checks on how groups of songs are compared."""

import numpy as np
from made_up import make_corpus

from stan import compare


def test_an_interval_is_wide_where_few_songs_decide():
    rng = np.random.default_rng(1)
    many, few = rng.normal(5, 1, 400), rng.normal(5, 1, 8)
    wide, narrow = (compare.interval(np.mean, songs) for songs in (few, many))
    assert narrow["low"] < narrow["value"] < narrow["high"]
    assert wide["high"] - wide["low"] > 3 * (narrow["high"] - narrow["low"])
    apart = compare.interval(lambda late, early: late.mean() - early.mean(), many + 2, many)
    assert 1.8 < apart["low"] < 2 < apart["high"] < 2.2


def test_bonus_songs_count_as_album_songs_but_skits_and_guest_verses_do_not():
    facts = {
        "ep": {"album": "Slim Shady EP"},
        "skit": {"is_skit": True},
        "guest": {"tier": 3},
    }
    songs, *_ = make_corpus({id: ["la"] for id in ("song", *facts)}, facts)
    assert compare.album_songs(songs)["song_id"].tolist() == ["song"]
