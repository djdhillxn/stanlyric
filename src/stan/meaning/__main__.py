"""Finds out what Eminem's songs are about.

ask    write the questions for the models, and the lyrics to make vectors of
build  join what the models say with the passages, and sort his into topics
game   play odd one out, which shows whether the topics mean anything
label  say by hand what some verses are about, and what the models got wrong
score  test the descriptions, the vectors and the topics
map    draw the page where songs about similar things lie close together
quiz   say which pairs of songs are alike: the ones we found, mixed with random ones
pairs  list the songs about the same thing in different words, and ask the models what they share
"""

import argparse

import pandas as pd

from stan.jobs import save_job
from stan.meaning.build import build_passages
from stan.meaning.describe import JOB, ask
from stan.meaning.game import play, score_each_topic, score_games
from stan.meaning.label import label
from stan.meaning.map import draw_map
from stan.meaning.pairs import add_answers, find_pairs, quiz, score_quiz
from stan.meaning.passages import load_passages
from stan.meaning.score import score_by_hand, score_descriptions, score_topics, score_vectors
from stan.meaning.topics import METHODS
from stan.paths import PROCESSED, ROOT
from stan.vectors import save_texts

STEPS = ["ask", "build", "game", "label", "score", "map", "quiz", "pairs"]


def main():
    parser = argparse.ArgumentParser(
        prog="python -m stan.meaning",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("step", choices=STEPS)
    step = parser.parse_args().step

    songs = pd.read_parquet(PROCESSED / "songs.parquet")
    if step == "ask":
        write_questions(songs)
        return
    if step == "build":
        passages, topics = build_passages(songs)
        passages.to_parquet(PROCESSED / "passages.parquet", index=False)
        topics.to_parquet(PROCESSED / "topics.parquet", index=False)
        print_topics(topics)
        return

    if not (PROCESSED / "passages.parquet").exists():
        raise SystemExit("Nothing to work with yet. Run `python -m stan.meaning build` first.")
    passages = pd.read_parquet(PROCESSED / "passages.parquet")
    topics = pd.read_parquet(PROCESSED / "topics.parquet")
    if step == "game":
        play(songs, passages, topics)
    elif step == "label":
        label(songs, passages)
    elif step == "score":
        print_scores(songs, passages, topics)
    elif step == "map":
        draw_map(songs, passages, topics)
    elif step == "quiz":
        quiz(find_pairs(songs, passages), songs, passages)
    elif step == "pairs":
        pairs = add_answers(find_pairs(songs, passages), passages)
        pairs.to_parquet(PROCESSED / "pairs.parquet", index=False)
        print_pairs(pairs, songs)


def write_questions(songs):
    passages = load_passages()
    texts = passages.groupby("song_id")["text"].agg(list)
    songs = songs[songs["song_id"].isin(texts.index)]
    questions = [ask(song, texts[song.song_id]) for song in songs.itertuples()]
    for path in save_job(JOB, questions), save_texts("passages", passages["text"]):
        print(f"Wrote {path.relative_to(ROOT)}")
    print(f"{len(songs)} songs, cut into {len(passages)} passages")


def print_topics(topics):
    for method in METHODS:
        print(f"\nTopics by {method}:\n")
        print(topics[topics["method"] == method].drop(columns="method").to_string(index=False))


def print_scores(songs, passages, topics):
    his = passages.dropna(subset=METHODS)
    for heading, table in [
        ("What the models said", score_descriptions(songs, passages)),
        ("How much of it is right, as marked by hand", score_by_hand(songs, passages)),
        ("How well closeness finds songs with the same subject", score_vectors(passages)),
        ("The topics by each method", score_topics(his, topics)),
        ("The games", score_games(songs, passages, topics)),
        ("Odd one out, topic by topic", score_each_topic(songs, passages, topics)),
    ]:
        if len(table):
            print(f"\n{heading}:\n\n{table.round(3).to_string(na_rep='')}")


def print_pairs(pairs, songs):
    title = songs.set_index("song_id")["title"]
    for pair in pairs.itertuples():
        print(f"{title[pair.one]} + {title[pair.other]}")
        if isinstance(pair.shared, str):
            print(f"    {pair.shared}{'' if pair.close else ' (a stretch)'}")
    print(f"\n{len(pairs)} pairs, {pairs['shared'].notna().sum()} of them with what they share")
    if len(quizzed := score_quiz(pairs)):
        print(f"\nIn the quiz:\n\n{quizzed.to_string()}")


if __name__ == "__main__":
    main()
