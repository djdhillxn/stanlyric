"""Vectors: long lists of numbers that stand for what a text means. Close vectors, close meanings.

`notebooks/run_models.ipynb` makes one for each text we give it, and for each sentence that the
models write about the songs. Vectors can be turned back into the text they were made from, so
those of the lyrics stay in data/, which Git ignores.
"""

import hashlib
import json

import numpy as np

from stan.jobs import ANSWERS, JOBS
from stan.paths import ROOT

BEST = "Qwen3-Embedding 8B"
SMALL = "GIST-small"  # it can run in a browser


def save_texts(name, texts):
    """Write a list of texts to make vectors of, and return the path."""
    JOBS.mkdir(parents=True, exist_ok=True)
    path = JOBS / f"{name}.json"
    path.write_text(json.dumps(list(texts)))
    return path


def load_vectors(model, texts):
    """The vectors that a model made of some texts. Each has length 1."""
    path = ANSWERS / f"{model}.npz"
    if not path.exists():
        raise SystemExit(f"{path.relative_to(ROOT)} is missing. The notebook makes it on Colab.")
    with np.load(path) as saved:
        rows = {id: row for row, id in enumerate(saved["ids"].tolist())}
        found = [rows.get(text_id(text)) for text in texts]
        if missing := found.count(None):
            raise SystemExit(f"{path.name} lacks {missing} of the texts. Run the notebook again.")
        return unit(saved["vectors"][found].astype("float32"))


def text_id(text):
    """What a text's vector is saved under."""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def unit(vectors):
    """The same vectors with length 1, so that the product of two says how close they are."""
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def center(vectors):
    """The same vectors without what they all have in common, again with length 1."""
    return unit(vectors - vectors.mean(axis=0))
