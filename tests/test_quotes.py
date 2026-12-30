"""Checks on finding quotes, with made-up songs that share made-up lines."""

import json
import random

import pandas as pd
import pytest
from made_up import make_corpus

from stan import jobs, page
from stan.jobs import MODELS
from stan.meaning import passages
from stan.quotes import ask, facts, label, links, picture, score
from stan.sections import performers

LINE = "crimson walrus juggles seventeen velvet hammers nightly beneath frozen chandeliers"
TWISTED = "crimson walrus never juggles seventeen purple hammers nightly beneath frozen chandeliers"
SHARED = "crimson walrus juggles seventeen hammers nightly beneath frozen chandeliers".split()
SAYING = "kettle marble window lantern copper feather pillow anchor"  # other artists have it too
DUET = "yonder pelican borrows tangerine umbrellas forever without apology"
DATES = {"old": "1999-02-23", "new": "2013", "newest": "2024-07-12"}


def make_song(name, *lines):
    """A song of twelve lines of its own words, and then these."""
    rng = random.Random(name)
    own = [f"{name.replace(' ', '')}{chr(97 + n)}{chr(97 + m)}" for n in range(9) for m in range(9)]
    return [*(" ".join(rng.choices(own, k=6)) for _ in range(12)), *lines]


@pytest.fixture
def made(tmp_path, monkeypatch):
    texts = {
        "old song": make_song("old song", LINE),
        "old saying": make_song("old saying", SAYING),
        "old duet": make_song("old duet", DUET),
        "new song": make_song("new song", TWISTED, "i miss golden years", "another one"),
        "new saying": make_song("new saying", SAYING, "(walrus hour)"),
        "new duet": make_song("new duet", DUET),
        "new remix": make_song("old song", "wobbling"),
        "newest song": make_song("newest song", LINE, LINE, "remember walrus hour today"),
        "newest single": make_song("newest single", "here is another one"),
        "newest sequel": make_song("newest sequel", "walrus hour is back"),
        "new version": make_song("new version", "nothing new"),
    }
    titles = {"old song": "Walrus Hour", "newest sequel": "Walrus Hour 2"}
    titles["new version"] = "Walrus Hour (remix)"
    about = {
        id: {"release_date": DATES[id.split()[0]], "year": int(DATES[id.split()[0]][:4])}
        | {"title": titles.get(id, id.title()), "disc": 1}
        | {
            "album": "Golden Years" if id.startswith("old") else "Another One"
        }  # and its bonus songs
        | {"performers": ["Eminem", "Proof"] if "duet" in id else ["Eminem"]}
        for id in texts
    }
    songs, lines, words = make_corpus(texts, about)
    words["ad_lib"] = words["text"].isin(["(walrus", "hour)"])
    words.to_parquet(tmp_path / "words.parquet")
    lines.to_parquet(tmp_path / "lines.parquet")
    for module in (links, performers, label, passages):
        monkeypatch.setattr(module, "PROCESSED", tmp_path)
    monkeypatch.setattr(ask, "LABELS", tmp_path / "labels" / "quotes.csv")
    monkeypatch.setattr(label, "LABELS", tmp_path / "labels" / "quotes.csv")
    monkeypatch.setattr(jobs, "JOBS", tmp_path / "jobs")
    monkeypatch.setattr(jobs, "ANSWERS", tmp_path / "answers")
    monkeypatch.setattr(score, "KNOWN", [{"newer": "new song", "older": "old song", "why": "So."}])
    monkeypatch.setattr(picture, "KNOWN", [])
    others = pd.DataFrame(
        {
            "artist": ["Nas", "Drake", "Björk"],
            "words": [make_song("x")[0].split(), *[SAYING.split()] * 2],
        }
    )
    return songs, lines, others


def find(made):
    songs, lines, others = made
    return links.find_links(songs, lines, others).set_index(["newer", "older", "kind"])


def test_a_line_counts_as_a_quote_even_if_he_twists_it(made):
    found = find(made)
    quote = found.loc[("new song", "old song", "quote")]
    assert quote["words"] == SHARED
    assert (quote["newer_lines"], quote["older_lines"]) == ([13], [13])
    exact = found.loc[("newest song", "old song", "quote")]
    assert exact["bits"] > quote["bits"] > links.ENOUGH
    # The same line three times is one phrase.
    assert (
        exact["phrase"]
        == quote["phrase"]
        == found.loc[("newest song", "new song", "quote"), "phrase"]
    )
    assert quote["his"]


def test_what_other_artists_say_too_is_not_a_quote(made):
    songs, lines, others = made
    pair = "new saying", "old saying", "quote"
    assert pair not in find(made).index
    # One other song could be a coincidence.
    assert find((songs, lines, others[:2])).loc[pair, "words"] == SAYING.split()


def test_a_line_that_repeats_an_earlier_one_does_not_count(made):
    songs, lines, others = made
    lines["repeated"] |= lines["text"].eq(TWISTED)
    assert ("new song", "old song", "quote") not in find((songs, lines, others)).index


def test_only_later_songs_can_name_a_song_or_an_album(made):
    found = find(made).reset_index()
    named = found[found["kind"] != "quote"]
    assert named[["newer", "older", "kind"]].to_numpy().tolist() == [
        ["new song", "Golden Years", "album"],
        ["newest song", "old song", "title"],
    ]


def test_a_remix_is_the_same_song_and_a_guest_is_not_him(made, tmp_path):
    found = find(made)
    assert found.loc[("new remix", "old song", "quote"), "version"]
    assert not found.loc[("new song", "old song", "quote"), "version"]
    assert not found.loc[("new duet", "old duet", "quote"), "his"]
    sections = {"song_id": ["old duet", "new duet"], "first_line": 13, "last_line": 13}
    people = {"performers": [["Eminem"], ["Eminem", "Proof"]]}
    pd.DataFrame(sections | people).to_parquet(tmp_path / "sections.parquet")
    assert find(made).loc[("new duet", "old duet", "quote"), "his"]


def answer(questions, model, given, name):
    rows = [
        {key: asked[key] for key in ("id", "text_id", "key")}
        | {"job": ask.JOB, "model": model, "answer": given, "problem": None, "time": 0}
        for asked in questions
    ]
    jobs.ANSWERS.mkdir(exist_ok=True)
    (jobs.ANSWERS / name).write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_the_models_see_both_passages_and_the_fan_has_the_last_word(made):
    songs, lines, _ = made
    table = find(made).reset_index()
    questions = ask.ask_all(table, songs, lines)
    jobs.save_job(ask.JOB, questions)
    content = {asked["id"]: asked["messages"][1]["content"] for asked in questions}
    quote = content["new song + old song + quote"]
    assert quote.startswith("Newer song: New Song (2013)\n") and TWISTED in quote and LINE in quote
    assert "Older song: Walrus Hour (1999)\n" in quote
    assert content["new song + Golden Years + album"].endswith("Golden Years (1999)")
    assert content["newest song + old song + title"].endswith("Walrus Hour (1999)")
    assert not any("remix" in id or "duet" in id for id in content)

    assert ask.add_answers(table, songs, lines)["means_it"].isna().all()
    quoting = {"judged": "callback", "tone": "proud", "why": f"He says {LINE} again."}
    answer(questions, MODELS[0], quoting, "one.jsonl")
    fair = {"judged": "habit", "tone": "neither", "why": "He likes odd animals."}
    answer(questions, MODELS[1], fair, "two.jsonl")
    said = ask.add_answers(table, songs, lines).set_index(ask.LINK)
    first = "new song", "old song", "quote"
    assert said.loc[first, "why"] == "He likes odd animals."
    assert said.loc[first, "means_it"] == False  # noqa: E712

    shown = label.choose_links(said.reset_index(), songs)
    one = next(link for link in shown if tuple(link[name] for name in ask.LINK) == first)
    assert one["answer"] is None
    marked = [word for part in one["passages"][0] for line in part for word, lit in line if lit]
    assert marked == SHARED
    label.save_label({**json.loads(json.dumps(one)), "answer": "no"})
    label.save_label({**json.loads(json.dumps(one)), "answer": "new"})
    said = ask.add_answers(table, songs, lines)
    assert said.set_index(ask.LINK).loc[first, "means_it"] == True  # noqa: E712
    by_hand = score.score_by_hand(said)
    assert by_hand["checked"].sum() == 1
    assert by_hand.iloc[0][["he means it", "new to the fan", "models agree"]].tolist() == [1, 1, 0]


def test_the_checks_know_what_was_found_and_what_luck_can_do(made, monkeypatch):
    songs, lines, others = made
    table = find(made).reset_index()
    known = score.score_known(table, songs)
    assert known["bits"].notna().tolist() == [True]
    monkeypatch.setattr(score, "RAPPERS", ["Nas"])
    assert score.score_luck(table, lines, others) == 0
    borrowed = pd.DataFrame({"artist": ["Nas"], "words": [LINE.split()]})
    assert score.score_luck(table, lines, pd.concat([others, borrowed])) > 0.5


@pytest.mark.filterwarnings("ignore:Polyfit may be poorly conditioned")  # there are three dates
def test_the_picture_and_the_facts_only_have_what_he_means(made, monkeypatch, tmp_path):
    songs, lines, _ = made
    table = find(made).reset_index().assign(tone="proud", why="He is proud of it.", means_it=True)
    table.loc[table["newer"] == "newest song", "means_it"] = False
    web = picture.collect(table, songs, lines)
    pairs = [
        (web["songs"][link["newer"]]["title"], web["songs"][link["older"]]["title"])
        for link in web["links"]
    ]
    assert pairs == [("New Song", "Walrus Hour")]
    assert web["links"][0]["at"] == [130, 130]
    missed = {"newer": "newest song", "older": "old duet", "why": "It has the same tune."}
    monkeypatch.setattr(picture, "KNOWN", [missed])
    assert len(picture.collect(table, songs, lines)["links"]) == 2
    monkeypatch.setattr(page, "EXPORT", tmp_path)
    monkeypatch.setattr(page, "ROOT", tmp_path)
    picture.draw_quotes(table, songs, lines)
    drawn = (tmp_path / "quotes.html").read_text()
    assert "He is proud of it." in drawn and "walrus juggles" not in drawn

    assert facts.most_quoted(table, songs).to_dict() == {"Walrus Hour": 1}
    assert facts.named_albums(table).loc["Golden Years", ["proud", "times"]].tolist() == [1, 1]
    assert facts.rewritten(table, songs)["newer"].tolist() == ["New Remix"]
    assert facts.lasting_phrases(table.assign(means_it=False), songs) == []
    assert facts.lasting_phrases(table.assign(means_it=True), songs) == [
        ["Walrus Hour", "New Song", "Newest Song"]
    ]
    change = facts.quotes_over_time(table, songs, lines)
    assert change["value"].notna().all()
