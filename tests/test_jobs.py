"""Checks on how questions are written for the models, and how their answers are read."""

import json

import pytest

from stan import jobs


@pytest.fixture(autouse=True)
def folders(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "JOBS", tmp_path / "jobs")
    monkeypatch.setattr(jobs, "ANSWERS", tmp_path / "answers")
    jobs.ANSWERS.mkdir()


def ask(id, text_id="v1", instructions="Name a color."):
    return jobs.question(id, text_id, instructions, f"The {id}", {})


def write_answers(file, *rows):
    (jobs.ANSWERS / file).write_text("".join(json.dumps(row) + "\n" for row in rows))


def answer(question, model, given, time=1):
    names = {name: question[name] for name in ("id", "text_id", "key")}
    return names | {"job": "colors", "model": model, "answer": given, "time": time}


def test_every_line_of_a_job_says_which_one_it_is():
    jobs.save_job("colors", [ask("sky"), ask("grass")])
    saved = [json.loads(line) for line in (jobs.JOBS / "colors.jsonl").open()]
    assert [(q["job"], q["id"]) for q in saved] == [("colors", "sky"), ("colors", "grass")]
    assert saved[0]["messages"][1] == {"role": "user", "content": "The sky"}


def test_the_latest_usable_answer_to_the_current_question_counts():
    sky, grass = ask("sky"), ask("grass")
    first, second = jobs.MODELS
    write_answers(
        "a file.jsonl",
        answer(sky, second, "gray"),
        answer(sky, first, "blue", time=2),
        answer(sky, first, "red", time=1),
        answer(sky, first, None, time=3),
        answer(ask("sky", "v2"), first, "about another text", time=4),
        answer(ask("sky", instructions="Name one color."), first, "other words", time=4),
    )
    write_answers("another.jsonl", answer(grass, first, None), answer(ask("sea"), first, "green"))
    answers = jobs.load_answers([sky, grass])
    assert answers.to_numpy().tolist() == [[first, "sky", "blue"], [second, "sky", "gray"]]


def test_a_sentence_that_quotes_one_of_its_songs_is_passed_over():
    lyrics = {"one": "red green blue white black gold", "other": "nothing at all"}
    asked = [ask("one + other"), ask("one"), ask("other")]
    first, second = jobs.MODELS
    quoting, fair = ({"why": f"He says {text}"} for text in (lyrics["one"], "red green blue"))
    write_answers(
        "answers.jsonl",
        *(answer(question, first, quoting) for question in asked),
        answer(asked[0], second, fair),
    )
    both, one, other = jobs.answers_about_songs(asked, "why", lyrics)
    assert both == ([quoting, fair], fair)
    assert one == ([quoting], {})
    assert other == ([quoting], quoting)  # it quotes a song that the question isn't about
