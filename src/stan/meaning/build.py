"""Builds the table of passages: their lines, what they are about, and the topics they fall into."""

import pandas as pd

from stan.meaning.describe import read_descriptions
from stan.meaning.passages import load_passages
from stan.meaning.topics import METHODS, describe_topics, find_topics, strongest


def build_passages(songs):
    """One row per passage, and a table of the topics. Passage 0 stands for the whole song.

    The description is from the most trusted model whose sentence doesn't quote the lyrics.
    Only his own passages have topics.
    """
    passages = load_passages()
    whole = passages.groupby("song_id", as_index=False).agg({"lines": "sum", "his": "mean"})
    whole = whole.assign(passage=0, his=whole["his"] > 0.5)
    table = pd.concat([whole, passages]).sort_values(["song_id", "passage"], ignore_index=True)

    said = read_descriptions(songs, passages)
    if said.empty:
        raise SystemExit("No answers yet. Put the files from Colab in data/answers/.")
    said = said[~said["quotes"]].drop_duplicates(["song_id", "passage"]).drop(columns="quotes")
    table = table.merge(said, how="left", on=["song_id", "passage"])

    his = table[table["his"] & (table["passage"] > 0) & table["about"].notna()]
    found = find_topics(his)
    topics = pd.DataFrame({method: strongest(found[method]) for method in METHODS}, his.index)
    return table.join(topics.astype("Int64")), describe_topics(his, found)
