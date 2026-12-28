"""Checks on how questions are written for the models, and how their answers are read."""

import json

import pytest

from stan import jobs


@pytest.fixture(autouse=True)
def folders(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "JOBS", tmp_path / "jobs")
    monkeypatch.setattr(jobs, "ANSWERS", tmp_path / "answers")
    jobs.ANSWERS.mkdir()


def write_answers(file, *rows):
    lines = [json.dumps({"job": "colors", "problem": None} | row) for row in rows]
    (jobs.ANSWERS / file).write_text("\n".join(lines) + "\n")


def test_a_job_puts_its_trial_questions_first():
    sky = jobs.question("sky", "v1", "Name a color.", "The sky", {})
    grass = jobs.question("grass", "v1", "Name a color.", "The grass", {}, trial=True)
    path = jobs.save_job("colors", [sky, grass])
    saved = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(q["job"], q["id"], q["trial"]) for q in saved] == [
        ("colors", "grass", True),
        ("colors", "sky", False),
    ]


def test_the_latest_usable_answer_to_the_current_question_counts():
    question = jobs.question("sky", "v2", "Name a color.", "The sky", {})
    reworded = jobs.question("sky", "v2", "Name one color.", "The sky", {})
    jobs.save_job("colors", [question])
    asked = {"id": "sky", "text_id": "v1", "key": question["key"], "model": "A"}
    write_answers(
        "a file.jsonl",
        asked | {"answer": "blue", "time": 2},
        asked | {"answer": "red", "time": 1},
        asked | {"answer": None, "problem": "not JSON", "time": 3},
        asked | {"answer": "old", "time": 3, "key": reworded["key"]},
        asked | {"answer": "other", "time": 3, "job": "shapes"},
    )
    write_answers(
        "another.jsonl", asked | {"model": "B", "answer": None, "problem": "refused", "time": 1}
    )
    answers = jobs.load_answers("colors").set_index("model")
    assert answers["answer"].dropna().to_dict() == {"A": "blue"}
    assert answers["problem"].dropna().to_dict() == {"B": "refused"}
    assert answers["text_id"].to_dict() == {"A": "v1", "B": "v1"}
