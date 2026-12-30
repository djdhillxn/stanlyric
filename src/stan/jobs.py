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

JOBS = ROOT / "data" / "jobs"
ANSWERS = ROOT / "data" / "answers"

# The models in the order we trust them.
MODELS = ["Gemma 4 31B", "Qwen3.8 27B"]


def question(id, text_id, instructions, content, schema, trial=False):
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
    names = {"id": id, "text_id": text_id, "key": key, "trial": trial}
    return names | {"messages": messages, "schema": schema}


def record(properties):
    """The JSON schema of an object that has all of these properties and no others."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


def save_job(name, questions):
    """Write a job with its trial questions first, and return the path."""
    for folder in (JOBS, ANSWERS):
        folder.mkdir(parents=True, exist_ok=True)
    path = JOBS / f"{name}.jsonl"
    in_order = sorted(questions, key=lambda q: not q["trial"])
    path.write_text("".join(json.dumps({"job": name, **q}) + "\n" for q in in_order))
    return path


def load_answers(name):
    """Every model's latest answer to each question of a job, whatever its file is called.

    Answers to old instructions are left out. Answers about an older text of the lyrics are kept,
    with its ID. `answer` is empty where the model never gave a usable one, and `problem` says why.
    """
    asked = {(q["id"], q["key"]) for q in _read(JOBS / f"{name}.jsonl")}
    rows = [row for path in sorted(ANSWERS.glob("*.jsonl")) for row in _read(path)]
    # The last one counts, so usable answers go last.
    latest = {
        (row["model"], row["id"]): row
        for row in sorted(rows, key=lambda row: (row["answer"] is not None, row["time"]))
        if row["job"] == name and (row["id"], row["key"]) in asked
    }
    columns = ["model", "id", "text_id", "answer", "problem"]
    return pd.DataFrame(latest.values(), columns=columns)


def _read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]
