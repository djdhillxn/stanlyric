"""Checks on finding out what songs are about, with made-up songs and made-up answers.

Each song keeps to one group of words. The songs of "wave" and "fish" are both about the sea, but
have no words in common.
"""

import base64
import json
import random
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from made_up import make_corpus

from stan import jobs, page, vectors
from stan.ir.__main__ import save_files
from stan.ir.index import build_index
from stan.ir.meaning import build_meaning, check_meaning
from stan.ir.search import Search
from stan.jobs import MODELS
from stan.meaning import describe, game, label, map, pairs, passages, score, topics
from stan.meaning import songs as closeness
from stan.meaning.build import build_passages
from stan.sections import performers
from stan.vectors import BEST, SMALL, text_id

# UMAP says how it was set up, and NMF that it could go on for longer.
pytestmark = pytest.mark.filterwarnings("ignore::UserWarning")

SUBJECTS = {"wave": "the sea", "fish": "the sea", "farm": "a farm", "star": "space"}
QUOTED = "wave 1"  # the most trusted model quotes the first passage of this song


def subject_of(song_id):
    return SUBJECTS[song_id.split()[0]]


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    """Six songs for each group of words, and all that is known about them."""
    folder = tmp_path_factory.mktemp("made")
    rng = random.Random(1)
    texts = {}
    for group in SUBJECTS:
        words = [f"{group}{chr(97 + n // 26)}{chr(97 + n % 26)}" for n in range(170)]
        for n in range(1, 7):
            texts[f"{group} {n}"] = [" ".join(rng.choices(words, k=6)) for _ in range(64)]
    songs, lines, words = make_corpus(texts)
    lines["stanza"] = (lines["line"] - 1) // 8 + 1
    for name, table in {"songs": songs, "lines": lines, "words": words}.items():
        table.to_parquet(folder / f"{name}.parquet")

    with pytest.MonkeyPatch.context() as patch:
        for module in (passages, performers, topics, closeness):
            patch.setattr(module, "PROCESSED", folder)
        patch.setattr(page, "EXPORT", folder / "export")
        patch.setattr(page, "ROOT", folder)
        for module in (jobs, vectors):
            patch.setattr(module, "JOBS", folder / "jobs")
            patch.setattr(module, "ANSWERS", folder / "answers")
        patch.setattr(label, "LABELS", folder / "labels" / "passages.csv")
        patch.setattr(pairs, "LABELS", folder / "labels" / "pairs.csv")
        patch.setattr(game, "LABELS", folder / "labels" / "game.csv")
        patch.setattr(game, "PLAYS", pd.DataFrame({"song_id": [*texts], "listeners": range(24)}))
        patch.setattr(pairs, "FAR", 0.25)  # all six songs with the same words
        same = {name: [id for id in texts if subject_of(id) == name] for name in SUBJECTS.values()}
        patch.setattr(score, "SUBJECTS", same)

        cut = passages.load_passages()
        said = answer_questions(songs, cut)
        groups = [list(SUBJECTS).index(id.split()[0]) for id in cut["song_id"]]
        save_vectors(dict(zip(cut["text"], groups, strict=True)) | said)
        table, found = build_passages(songs)
        yield SimpleNamespace(
            songs=songs, lines=lines, words=words, passages=table, topics=found, folder=folder
        )


def answer_questions(songs, cut):
    """Pretend that both models answered. Returns their sentences, each with a number for what it
    is about."""
    texts = cut.groupby("song_id")["text"].agg(list)
    questions = [describe.ask(song, texts[song.song_id]) for song in songs.itertuples()]
    jobs.save_job(describe.JOB, questions)
    numbers = {name: 4 + n for n, name in enumerate(dict.fromkeys(SUBJECTS.values()))}
    sentences = {}
    for model in MODELS:
        rows = []
        for asked in questions:
            id, subject = asked["id"], subject_of(asked["id"])
            about = f"He thinks of {subject} in part {{}} of {id}, says {model}."
            facts = {"theme": subject, "people": ["Kim", "", "Kim"], "mood": "sad"}
            said = {
                str(n): {"about": about.format(n), **facts, "story": "his life"}
                for n in range(1, len(texts[id]) + 1)
            }
            if id == QUOTED and model == MODELS[0]:
                said["1"]["about"] = "He says " + texts[id][0].splitlines()[0]
            given = {"passages": said, "about": about.format(0), "theme": subject}
            sentences |= dict.fromkeys([given["about"]], numbers[subject])
            sentences |= dict.fromkeys([part["about"] for part in said.values()], numbers[subject])
            rows.append(answer_row(asked, model, given))
        write_rows(f"{model}.jsonl", rows)
    return sentences


def answer_row(asked, model, given, job=describe.JOB):
    names = {name: asked[name] for name in ("id", "text_id", "key")}
    return names | {"job": job, "model": model, "answer": given, "problem": None, "time": 0}


def write_rows(name, rows):
    jobs.ANSWERS.mkdir(exist_ok=True)
    (jobs.ANSWERS / name).write_text("".join(json.dumps(row) + "\n" for row in rows))


def make_vector(text, number):
    noise = np.random.default_rng(int(text_id(text), 16)).normal(0, 0.1, 16)
    return np.eye(16)[number] + noise


def save_vectors(numbers):
    """A vector for each text. Texts with the same number get vectors that are close."""
    made = np.array([make_vector(text, number) for text, number in numbers.items()])
    for model in (BEST, SMALL):
        ids = [text_id(text) for text in numbers]
        np.savez(vectors.ANSWERS / f"{model}.npz", ids=ids, vectors=made.astype("float16"))


# Passages


@pytest.mark.parametrize(
    ("stanzas", "sizes"),
    [([6, 4, 5, 9], [6, 9, 9]), ([12, 12], [12, 12]), ([4, 4, 4, 4], [8, 8]), ([24], [12, 12])],
)
def test_a_passage_ends_where_a_stanza_does_if_it_can(stanzas, sizes):
    _, lines, _ = make_corpus({"a": [f"line {n}" for n in range(sum(stanzas))]})
    lines["stanza"] = np.repeat(range(len(stanzas)), stanzas)
    assert passages.cut_passages(lines)["lines"].str.len().tolist() == sizes


def test_every_new_line_is_in_one_passage_and_none_is_long():
    rng = random.Random(3)
    texts = {
        str(n): [str(rng.randrange(60)) for _ in range(rng.randrange(1, 99))] for n in range(9)
    }
    _, lines, _ = make_corpus(texts)
    lines["stanza"] = np.cumsum([rng.random() < 0.2 for _ in range(len(lines))])
    cut = passages.cut_passages(lines)
    new = lines[~lines["repeated"]]
    assert cut["lines"].explode().tolist() == new["line"].tolist()
    assert "\n".join(cut["text"]).splitlines() == new["text"].tolist()
    assert cut["lines"].str.len().max() <= 2 * passages.SIZE


def test_a_passage_with_a_guest_is_his_if_he_performs_most_of_it(tmp_path, monkeypatch):
    for module in (passages, performers):
        monkeypatch.setattr(module, "PROCESSED", tmp_path)
    texts = {id: [f"{id} {n}" for n in range(16)] for id in ("alone", "both")}
    songs, lines, _ = make_corpus(texts, {"both": {"performers": ["Eminem", "Proof"]}})
    lines["stanza"] = (lines["line"] - 1) // 8
    songs.to_parquet(tmp_path / "songs.parquet")
    lines.to_parquet(tmp_path / "lines.parquet")
    assert passages.load_passages()["his"].tolist() == [True, True, False, False]
    sections = [("both", 1, 5, ["Eminem"]), ("both", 6, 13, ["Proof"])]
    sections += [("both", 14, 16, ["Eminem", "Proof"])]
    columns = ["song_id", "first_line", "last_line", "performers"]
    pd.DataFrame(sections, columns=columns).to_parquet(tmp_path / "sections.parquet")
    assert passages.load_passages()["his"].tolist() == [True, True, True, False]


# Descriptions


def test_a_question_names_the_performers_but_not_the_song(made):
    asked = describe.ask(made.songs.iloc[0], ["one\ntwo", "three"])
    content = asked["messages"][1]["content"]
    assert content == "Performers: Eminem\n\nPassage 1\none\ntwo\n\nPassage 2\nthree"
    assert asked["schema"]["properties"]["passages"]["required"] == ["1", "2"]


def test_a_sentence_may_repeat_five_words_in_a_row_but_not_six():
    lyrics = describe.long_runs("I don't want you to go,\naway from me")
    assert lyrics & describe.long_runs("He says: dont want you to GO away!")
    assert not lyrics & describe.long_runs("He says: dont want you to GO now!")


def test_descriptions_come_from_the_most_trusted_model_that_does_not_quote(made):
    said = made.passages.set_index(["song_id", "passage"])
    assert said["about"].notna().all()
    assert said["model"].value_counts().to_dict() == {MODELS[0]: 24 * 9 - 1, MODELS[1]: 1}
    assert said.loc[(QUOTED, 1), "model"] == MODELS[1]
    # The whole song is passage 0. It has all lines, but no text of its own.
    assert said.loc[(QUOTED, 0), "lines"] == [*range(1, 65)]
    assert pd.isna(said.loc[(QUOTED, 0), "text"])
    # Nobody is named twice, or without a name.
    assert said.loc[(QUOTED, 2), "people"] == ["Kim"]


def test_answers_about_older_lyrics_are_left_out(made):
    cut = made.passages[made.passages["passage"] > 0].copy()
    cut.loc[cut["song_id"] == QUOTED, "text"] += " again"
    said = describe.read_descriptions(made.songs, cut)
    assert set(made.songs["song_id"]) - set(said["song_id"]) == {QUOTED}


def test_nothing_can_be_built_before_there_are_answers(made, monkeypatch, tmp_path):
    monkeypatch.setattr(jobs, "ANSWERS", tmp_path)
    with pytest.raises(SystemExit, match="No answers yet"):
        build_passages(made.songs)


# Vectors


def test_vectors_come_back_in_the_order_of_the_texts(made):
    texts = made.passages["about"].iloc[[5, 2, 5]]
    found = vectors.load_vectors(BEST, texts)
    assert np.allclose(np.linalg.norm(found, axis=1), 1)
    assert np.allclose(found[0], found[2]) and not np.allclose(found[0], found[1])


def test_missing_vectors_are_not_passed_over(made, monkeypatch):
    with pytest.raises(SystemExit, match="lacks 1 of the texts"):
        vectors.load_vectors(BEST, [made.passages["about"].iloc[0], "something new"])
    monkeypatch.setattr(vectors, "ROOT", made.folder)
    with pytest.raises(SystemExit, match="another.npz is missing"):
        vectors.load_vectors("another", [])


# Topics


@pytest.mark.parametrize(
    ("method", "kind"),
    [("sentences", subject_of), ("lyrics", lambda id: id.split()[0]), ("words", subject_of)],
)
def test_each_topic_holds_one_kind_of_song(made, method, kind):
    his = made.passages[made.passages["passage"] > 0]
    kinds = his["song_id"].map(kind)[his[method] >= 0]
    assert len(kinds) > 0.7 * len(his)
    by_topic = pd.crosstab(kinds, his[method])
    assert set(by_topic.idxmax()) == set(kinds)
    assert by_topic.max().sum() > 0.95 * len(kinds)


def test_the_biggest_topic_comes_first(made):
    for _, found in made.topics.groupby("method"):
        assert found["topic"].tolist() == [*range(len(found))]
        assert found["passages"].is_monotonic_decreasing


def test_topics_are_named_by_what_was_said(made):
    found = made.topics[made.topics["method"] == "sentences"]
    assert set(found["name"]) == set(SUBJECTS.values())
    for topic in found.itertuples():
        groups = {word[:4] for word in topic.words.split()}
        assert {SUBJECTS[group] for group in groups} == {topic.name}
    his = made.passages[made.passages["passage"] > 0]
    assert found["passages"].tolist() == his["sentences"].value_counts()[found["topic"]].tolist()


def test_no_topic_swallows_the_others(monkeypatch):
    # Six groups side by side and two far away, which is how UMAP often places them.
    middles = [(4 * n, 0) for n in range(6)] + [(0, 100), (0, -100)]
    rng = np.random.default_rng(0)
    places = np.concatenate([rng.normal(middle, 1, (50, 2)) for middle in middles])
    squeeze = SimpleNamespace(fit_transform=lambda far: places)
    monkeypatch.setattr(topics, "UMAP", lambda **options: squeeze)
    monkeypatch.setattr(topics, "LEAST", 0.05)
    sizes = topics.sort_passages(places, None, seed=0).sum(axis=0)
    assert len(sizes) == 8
    assert max(sizes) < 0.2 * len(places)


def test_an_unlucky_run_does_not_count(monkeypatch):
    halves, thirds = np.repeat(np.eye(2), 6, axis=0), np.repeat(np.eye(3), 4, axis=0)
    asked = []

    def sort_passages(source, count, seed):
        asked.append((source, count))
        return halves if seed == 0 else thirds

    sources = {method: method for method in topics.METHODS}
    monkeypatch.setattr(topics, "load_sources", lambda passages: sources)
    monkeypatch.setattr(topics, "sort_passages", sort_passages)
    found = topics.find_topics(None)
    assert all(weights is thirds for weights in found.values())
    # Word counts can't tell how many topics there are, so they get as many as the sentences.
    assert set(asked) == {("sentences", None), ("lyrics", 3), ("words", 3)}


def test_words_fit_together_if_they_share_passages():
    counts = topics.CountVectorizer().fit_transform(["sun moon", "sun moon", "rain", "rain fog"])
    names = np.array(["fog", "moon", "rain", "sun"])
    assert score.coherence(counts, names, ["moon", "sun"]) == pytest.approx(1)
    assert score.coherence(counts, names, ["moon", "rain"]) == -1
    assert 0 < score.coherence(counts, names, ["fog", "rain"]) < 1


# Scores


def test_only_songs_with_a_known_subject_count(monkeypatch):
    monkeypatch.setattr(score, "SUBJECTS", {"rain": ["a", "b"], "snow": ["c"]})
    closeness = np.array([[1, 0.5, 0.1, 0.9], [0.5, 1, 0.2, 0], [0.1, 0.2, 1, 0], [0.9, 0, 0, 1]])
    assert score.same_subject(closeness, ["a", "b", "c", "unknown"]) == 1
    assert score.same_subject(-closeness, ["a", "b", "c", "unknown"]) == 0


def test_songs_with_a_shared_subject_are_closer_by_meaning_than_by_words(made):
    table = score.score_vectors(made.passages)
    assert table.loc[BEST, "sentences"] > 0.99
    # Half of the songs about the sea have none of the words of the other half.
    assert table.loc["shared words", "lyrics"] < 0.9


def test_the_scores_cover_both_models_and_all_methods(made):
    said = score.score_descriptions(made.songs, made.passages)
    assert said.index.tolist() == MODELS
    assert said["songs"].tolist() == [24, 24]
    assert said["sentences"].tolist() == [24 * 9, 24 * 9]
    assert said["quotes"].tolist() == [pytest.approx(1 / 24 / 9), 0]
    table = score.score_topics(made.passages.dropna(subset=topics.METHODS), made.topics)
    assert table.index.tolist() == topics.METHODS
    assert table.loc["sentences", "same subject"] > 0.99
    assert table.loc["sentences", "reruns agree"] > 0.5


def test_verses_can_be_labeled_by_hand(made):
    verses = label.choose_verses(made.songs, made.passages)
    assert len(verses) == label.COUNT
    assert not any(verse["saved"] for verse in verses)
    # With another song, the rest stay in the same order.
    others = [verse["text"] for verse in verses if verse["song_id"] != QUOTED]
    before = made.passages[made.passages["song_id"] != QUOTED]
    earlier = [verse["text"] for verse in label.choose_verses(made.songs, before)]
    assert earlier[: len(others)] == others
    # Which model comes first says nothing.
    first = {v["descriptions"][0]["model"] for v in verses if len(v["descriptions"]) == 2}
    assert first == set(MODELS)

    his = made.passages.dropna(subset=topics.METHODS)
    for n, verse in enumerate(verses[: score.ENOUGH]):
        verse["theme"] = subject_of(verse["song_id"]).title()
        for said in verse["descriptions"]:
            said["wrong"] = ["about", "mood"] if said["model"] == MODELS[1] else []
        if n == score.ENOUGH - 1:  # a few verses don't say much about the topics
            assert score.score_topics(his, made.topics)["like by hand"].isna().all()
        label.save_label(json.loads(json.dumps(verse)))
    label.save_label(
        verses[0] | {"theme": "changed", "descriptions": verses[0]["descriptions"][:1]}
    )
    label.save_label(verses[0])
    assert not label.load_labels().duplicated([*label.PLACE, "model"]).any()
    again = label.choose_verses(made.songs, made.passages)
    assert again == [verse | {"saved": n < score.ENOUGH} for n, verse in enumerate(verses)]

    right = score.score_by_hand(made.songs, made.passages)
    assert right.loc[MODELS[0], label.PARTS].tolist() == [1, 1, 1, 1, 1]
    assert right.loc[MODELS[1], label.PARTS].tolist() == [0, 1, 0, 1, 1]
    table = score.score_topics(his, made.topics)
    assert table.loc["sentences", "like by hand"] > table.loc["lyrics", "like by hand"] > 0


# The map


def test_the_map_puts_songs_near_those_about_the_same_thing(made):
    data = map.collect(made.songs, made.passages, made.topics)
    titles = [song["title"].removeprefix("Song ") for song in data["songs"]]
    assert titles == sorted(titles)
    for id, song in zip(titles, data["songs"], strict=True):
        assert {subject_of(titles[n]) for n in song["meaning"]} == {subject_of(id)}
        assert {titles[n].split()[0] for n in song["words"]} == {id.split()[0]}
        assert all(0 <= x <= 100 for x in (*song["umap"], *song["pca"]))
    assert data["lights"]["Mood"] == {"Sad": [100] * 24}
    assert data["lights"]["Person"] == {"Kim": [100] * 24}
    assert {area["name"] for area in data["areas"]["umap"]} <= {"The sea", "A farm", "Space"}


def test_the_map_has_no_lyrics_and_cannot_be_broken_by_a_title(made):
    songs = made.songs.assign(title="</script><b>")
    map.draw_map(songs, made.passages, made.topics)
    drawn = (made.folder / "export" / "map.html").read_text()
    assert "__DATA__" not in drawn and "</script><b>" not in drawn
    data = re.search(r'<script type="application/json" id="data">(.+?)</script>', drawn, re.S)
    assert json.loads(data[1])["songs"][0]["title"] == "</script><b>"
    assert not set(re.findall(r"\w+", drawn)) & set(made.words["text"])


def test_names_with_other_capitals_light_up_together(made):
    table = made.passages[made.passages["passage"] > 0].copy()
    table["people"] = [["his mother"] if n % 2 else ["His mother"] for n in range(len(table))]
    lights = map.find_lights(made.songs["song_id"].tolist(), table, made.topics)
    assert lights["Person"].to_dict("list") == {"His mother": [1.0] * 24}


# Pairs


def test_pairs_share_a_subject_but_not_the_words(made):
    found = pairs.find_pairs(made.songs, made.passages)
    assert len(found)
    for pair in found.itertuples():
        assert {pair.one.split()[0], pair.other.split()[0]} == {"wave", "fish"}


def test_pairs_get_a_sentence_that_does_not_quote(made):
    found = pairs.find_pairs(made.songs, made.passages)
    asked = pairs.add_answers(found, made.passages)
    assert asked["shared"].isna().all()
    path = jobs.JOBS / "pairs.jsonl"
    questions = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(questions) == len(found)
    text = questions[0]["messages"][1]["content"]
    assert text.startswith("Song A\nHe thinks of the sea in part 0 of ")
    assert text.count("He thinks of the sea") == 2 * 9

    quote = "Both say " + made.lines.set_index("song_id")["text"][found["one"][0]].iloc[0]
    sentences = [quote, "Both are about the sea."]
    for model, sentence in zip(MODELS, sentences, strict=True):
        rows = [
            answer_row(q, model, {"shared": sentence, "close": model == MODELS[1]}, "pairs")
            for q in questions[:1]
        ]
        write_rows(f"{model} on pairs.jsonl", rows)
    answered = pairs.add_answers(found, made.passages)
    assert answered["shared"].dropna().tolist() == ["Both are about the sea."]
    assert answered["close"].dropna().tolist() == [True]


def test_the_quiz_mixes_in_random_pairs_and_can_be_stopped(made, monkeypatch, capsys):
    found = pairs.find_pairs(made.songs, made.passages)
    replies = iter(["y", "", "N", "what?", "q"])
    monkeypatch.setattr("builtins.input", lambda text: next(replies))
    pairs.quiz(found, made.songs, made.passages)
    assert pairs.load_labels()["alike"].tolist() == [True, False]

    asked = []
    monkeypatch.setattr("builtins.input", lambda text: asked.append(text) or "y")
    pairs.quiz(found, made.songs, made.passages)
    count = min(len(found), pairs.QUIZ)
    assert len(asked) == 2 * count - 2
    assert not pairs.load_labels().duplicated(["one", "other"]).any()
    table = pairs.score_quiz(pairs.add_answers(found, made.passages))
    assert table.loc["random", "pairs"] == count
    assert table["pairs"].sum() == 2 * count


# Games


def test_the_odd_one_comes_from_another_topic_and_no_song_is_in_a_round_twice(made):
    rounds = game.make_rounds(made.songs, made.passages, made.topics)
    assert rounds == game.make_rounds(made.songs, made.passages, made.topics)
    odd = [one for one in rounds if one["game"] == "odd"]
    assert len(odd) == game.ROUNDS * (made.topics["method"] == "sentences").sum()
    for one in odd:
        songs = [re.search(r"of (\w+ \d)", card)[1] for card in one["cards"]]
        assert len(set(songs)) == game.CARDS
        others = songs[: one["right"]] + songs[one["right"] + 1 :]
        assert {subject_of(song) for song in others} == {one["clue"]}
        assert subject_of(songs[one["right"]]) != one["clue"]


def test_a_description_never_has_a_word_of_the_title(made, monkeypatch):
    # "Song farm 1" and so on: the descriptions say "farm" as well.
    assert not game._find_songs(made.songs, made.passages, random.Random(1))
    songs = made.songs.assign(title=[f"Tune {n}" for n in "abcdefghijklmnopqrstuvwx"])
    monkeypatch.setattr(game, "FAMOUS", 10)
    rounds = game._find_songs(songs, made.passages, random.Random(1))
    assert len(rounds) == 10
    title = songs.set_index("song_id")["title"]
    for one in rounds:
        assert title[re.search(r"of (\w+ \d)", one["clue"])[1]] == one["cards"][one["right"]]
        assert len(set(one["cards"])) == game.CARDS
        # Only the ten songs with the most listeners take part.
        assert set(one["cards"]) <= set(title.iloc[-10:])


def test_the_fan_and_the_models_play_the_same_rounds(made, monkeypatch):
    tables = made.songs, made.passages, made.topics
    shown = {}

    def serve(html, load, save):
        rounds = shown["rounds"] = load()
        for n, one in enumerate(rounds):
            save({"id": one["id"], "right": n % 2 == 0})
        save({"id": rounds[0]["id"], "right": False})  # the last answer counts

    monkeypatch.setattr(game, "serve", serve)
    game.play(*tables)
    assert all(one["saved"] is None for one in shown["rounds"])
    path = jobs.JOBS / "game.jsonl"
    questions = [json.loads(line) for line in path.read_text().splitlines()]
    rounds = {one["id"]: one for one in shown["rounds"]}
    assert {asked["id"] for asked in questions} == set(rounds)
    given = [{"card": rounds[asked["id"]]["right"] + 1} for asked in questions]
    rows = [
        answer_row(*row, "game") for row in zip(questions, [MODELS[0]] * 99, given, strict=False)
    ]
    write_rows("game.jsonl", rows)

    table = game.score_games(*tables)["right"]
    assert table["odd", MODELS[0]] == 1
    assert table["odd", "you"] == pytest.approx(
        (len(rounds) // 2 - 1 + len(rounds) % 2) / len(rounds)
    )
    by_topic = game.score_each_topic(*tables)
    assert set(by_topic.index) == set(SUBJECTS.values())
    assert by_topic["rounds"].sum() == 2 * len(rounds)
    drawn = (made.folder / "export" / "game.html").read_text()
    assert not set(re.findall(r"\w+", drawn)) & set(made.words["text"])


# Search


def test_search_finds_a_song_by_what_it_is_about(made):
    index = build_index(made.songs, made.lines, made.words)
    meaning = build_meaning(index, made.passages)
    check_meaning(meaning, index, made.lines)
    search = Search(index, meaning)
    ids = [song["doc_id"] for song in search.songs]
    vector = make_vector("something about the sea", 4)
    first = [ids[song] for song, _ in search.rank("none of the words", vector=vector)[:12]]
    assert {subject_of(id) for id in first} == {"the sea"}
    # A line that someone remembers still comes first.
    line = made.lines[made.lines["song_id"] == "farm 3"]["text"].iloc[9]
    assert ids[search.rank(line, vector=vector)[0][0]] == "farm 3"
    for song, similar in meaning["similar"].items():
        assert {subject_of(ids[n]) for n in similar} == {subject_of(ids[song])}


def test_skits_can_still_be_found_by_their_words(made):
    skit = make_corpus({"skit": ["hello there"]}, {"skit": {"is_skit": True}})
    tables = zip((made.songs, made.lines, made.words), skit, strict=True)
    index = build_index(*(pd.concat(both, ignore_index=True) for both in tables))
    search = Search(index, build_meaning(index, made.passages))
    vector = make_vector("something about the sea", 4)
    assert len(search.rank("hello there", vector=vector)) == 24
    ((skit, score),) = search.rank("hello there", "skits", vector)
    assert search.songs[skit]["doc_id"] == "skit" and score > 0


def test_the_page_gets_sentences_with_their_vectors_but_no_lyrics(made, tmp_path):
    save_files(made.songs, made.lines, made.words, made.passages, tmp_path)
    text = (tmp_path / "stan_web_meaning.json").read_text()
    assert not set(re.findall(r"[a-z]+", text)) & set(made.words["text"])
    data = json.loads(text)
    found = np.frombuffer(base64.b64decode(data["vectors"]), "int8").astype(float)
    found = vectors.unit(found.reshape(len(data["sentences"]), -1))
    exact = vectors.load_vectors(SMALL, data["sentences"])
    assert (found * exact).sum(axis=1).min() > 0.999
    assert data["lines"][:3] == [[1, 64], [1, 8], [9, 16]]


def test_a_sentence_that_quotes_stops_the_export(made):
    index = build_index(made.songs, made.lines, made.words)
    table = made.passages.copy()
    line = made.lines["text"].iloc[70]
    row = table.index[(table["song_id"] == made.lines["song_id"].iloc[70])][0]
    meaning = build_meaning(index, table)
    meaning["sentences"][row] = f"He says {line}"
    with pytest.raises(ValueError, match="quotes its lyrics"):
        check_meaning(meaning, index, made.lines)
