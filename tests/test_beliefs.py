"""Checks on how the data is held against the beliefs of fans."""

import numpy as np
import pytest
from made_up import make_corpus

from stan import beliefs


@pytest.mark.parametrize(
    ("status", "locked"), [("draft, not locked", False), ("Locked on 2027-01-02", True)]
)
def test_only_the_status_line_locks_the_list(tmp_path, monkeypatch, status, locked):
    file = tmp_path / "beliefs.md"
    file.write_text(f"# Beliefs\n\n**Status: {status}.** Change it to `Locked` when it is done.\n")
    monkeypatch.setattr(beliefs, "BELIEFS", file)
    assert beliefs.locked() is locked


def test_a_belief_needs_a_clear_difference():
    rng = np.random.default_rng(1)
    early, late = rng.normal(4, 1, 60), rng.normal(6, 1, 60)

    def faster(late, early):
        return late.mean() - early.mean()

    found = beliefs.judge(faster, late, early)
    assert found["low"] < found["value"] < found["high"]
    assert found["verdict"] == "confirmed"
    assert beliefs.judge(faster, early, late)["verdict"] == "contradicted"
    assert beliefs.judge(faster, early[:30], early[30:])["verdict"] == "not detected"


def test_a_belief_is_about_the_studio_albums():
    facts = {
        "ep": {"album": "Slim Shady EP"},
        "skit": {"is_skit": True},
        "guest": {"tier": 3},
    }
    songs, *_ = make_corpus({id: ["la"] for id in ("song", *facts)}, facts)
    assert beliefs.album_songs(songs)["song_id"].tolist() == ["song"]
