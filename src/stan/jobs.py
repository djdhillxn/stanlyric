"""Questions for the open models on Google Colab, and the answers that come back.

A job is a file with one question per line: the messages for the model, and a JSON schema that
says what its answer must look like. `notebooks/run_models.ipynb` puts the questions to each model
and writes a file with one answer per line. Questions contain lyrics, so both kinds of file stay
in data/, which Git ignores.
"""

import hashlib
import json

import pandas as pd

from stan.paths import ROOT
from stan.text import long_runs

JOBS = ROOT / "data" / "jobs"
ANSWERS = ROOT / "data" / "answers"

# The models in the order we trust them.
MODELS = ["Gemma 4 31B", "Qwen3.8 27B"]


def question(id, text_id, instructions, content, schema):
    """One line of a job, about the lyrics that `text_id` stands for.

    The key changes with the instructions and the form of the answer, so old answers can't be
    mistaken for new ones.
    """
    messages = [
        {"role": "system", "content": instructions},
        {"role": "user", "content": content},
    ]
    wording = json.dumps([instructions, schema], sort_keys=True)
    key = hashlib.sha256(wording.encode()).hexdigest()[:12]
    return {"id": id, "text_id": text_id, "key": key, "messages": messages, "schema": schema}


def record(properties):
    """The JSON schema of an object that has all of these properties and no others."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def save_job(name, questions):
    """Write a job for the notebook."""
    JOBS.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps({"job": name, **asked}) + "\n" for asked in questions)
    (JOBS / f"{name}.jsonl").write_text(text)


def load_answers(questions):
    """Every model's latest usable answer to each of these questions, the most trusted model first.

    Answers to older instructions, or about an older text of the lyrics, are left out.
    """
    names = ["id", "text_id", "key"]
    asked = {tuple(one[name] for name in names) for one in questions}
    files = sorted(ANSWERS.glob("*.jsonl"))
    rows = [json.loads(line) for file in files for line in file.read_text().splitlines()]
    latest = {
        (row["model"], row["id"]): row
        for row in sorted(rows, key=lambda row: row["time"])
        if row["answer"] and tuple(row[name] for name in names) in asked
    }
    table = pd.DataFrame(latest.values(), columns=["model", "id", "answer"])
    return table.sort_values("model", key=lambda names: names.map(MODELS.index), kind="stable")


def answers_about_songs(questions, sentence, lyrics):
    """For each question: every model's answer, and the first one with a sentence we can publish.

    That is a sentence that doesn't quote the songs it is about. The ID of a question has their IDs,
    with " + " in between.
    """
    given = {asked["id"]: [] for asked in questions}
    for row in load_answers(questions).itertuples():
        given[row.id].append(row.answer)
    found = []
    for id, answers in given.items():
        songs = set().union(*(long_runs(lyrics.get(song, "")) for song in id.split(" + ")))
        fine = (answer for answer in answers if songs.isdisjoint(long_runs(answer[sentence])))
        found.append((answers, next(fine, {})))
    return found
