"""Builds every table and picture from what is there, and puts what they say on one page.

What the songs are about has to come from Google Colab. Without it, those parts are left out.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from stan.corpus import load_corpus
from stan.crowd import facts as crowd_facts
from stan.crowd.build import build_crowd
from stan.crowd.picture import draw_crowd
from stan.crowd.score import score_crowd
from stan.jobs import MODELS
from stan.meaning.game import draw_game, score_games, score_topics_by_game
from stan.meaning.map import draw_map
from stan.meaning.pairs import add_answers as add_shared
from stan.meaning.pairs import score_pairs
from stan.meaning.passages import load_lyrics
from stan.meaning.score import score_descriptions, score_topics, score_vectors
from stan.meaning.topics import METHODS
from stan.page import draw
from stan.paths import PROCESSED
from stan.quotes import facts as quote_facts
from stan.quotes.ask import add_answers as add_verdicts
from stan.quotes.build import load_links
from stan.quotes.picture import draw_quotes
from stan.quotes.score import score_known
from stan.sections.build import score_sections
from stan.sections.sheets import load_sheets
from stan.sections.splits import load_splits
from stan.speed import facts as speed_facts
from stan.speed.picture import draw_speed
from stan.speed.rate import measure, time_lines
from stan.speed.score import score_records, score_tempos
from stan.speed.tempo import add_tempo, find_tempos

PAGE = Path(__file__).with_name("results.html")
# Columns that are shares of something.
SHARES = {
    "share",
    "the same",
    "by luck",
    "difference",
    "right",
    "give or take",
    "belong together",
    "same performers",
    "Eminem or not",
    "quotes",
    "same meaning",
    "left out",
}
FROM_COLAB = ["passages", "topics", "pairs", "rounds"]  # the tables that the models made possible


def build():
    """Build everything, and save the page as data/export/index.html."""
    songs, lines = load_corpus()
    paths = {name: PROCESSED / f"{name}.parquet" for name in FROM_COLAB}
    tables = {name: pd.read_parquet(path) for name, path in paths.items() if path.exists()}
    ready = len(tables) == len(FROM_COLAB)
    about = [tables["passages"], tables["topics"]] if ready else []

    parts, checks = [], []
    if ready:
        parts += [show_topics(songs, *about, checks), show_pairs(songs, tables, checks)]
    parts.append(show_quotes(songs, lines, checks))
    parts.append(show_speed(songs, lines, about, checks))
    parts.append(show_crowd(songs, lines, about, checks))
    if ready:
        parts.append(show_game(tables["rounds"], checks))
        sheets = load_sheets()
        found = score_sections(sheets, load_splits(sheets))
        checks.append(_table("Who raps what, in songs with several performers", found, True))
    parts.append(
        {
            "title": "How far to trust all this",
            "text": "Every part is tested without anyone's help: against numbers that others "
            "published, against luck, or by letting the two models check each other.",
            "tables": checks,
        }
    )
    draw(PAGE, parts, "index")
    print("Everything is on one page: data/export/index.html")


def show_topics(songs, passages, topics, checks):
    print("What the songs are about", flush=True)
    draw_map(songs, passages, topics)
    his = passages.dropna(subset=METHODS)
    checks += [
        _table("What the models said about the songs", score_descriptions(songs, passages), True),
        _table(
            "Do songs with the same subject lie close together? Luck is 0.5",
            score_vectors(passages),
            True,
        ),
        _table("Three ways to find topics", score_topics(his, topics), True),
    ]
    best = topics[topics["method"] == "sentences"].drop(columns=["method", "topic"])
    return {
        "title": "What his songs are about",
        "text": "Every dot is a song, and songs about similar things lie close together. The "
        "topics come from plain sentences that the models wrote about every verse.",
        "picture": "map.html",
        "tables": [_table("His topics", best)],
    }


def show_pairs(songs, tables, checks):
    print("Same song, different words", flush=True)
    pairs = add_shared(tables["pairs"], tables["passages"], load_lyrics())
    checks.append(
        _table("Do the pairs belong together? As both models see it", score_pairs(pairs), True)
    )
    title = songs.set_index("song_id")["title"]
    good = pairs[pairs["close"] & pairs["meaning"].notna()]
    names = {"one": good["one"].map(title), "other": good["other"].map(title)}
    return {
        "title": "Same song, different words",
        "text": "Songs that are about the same thing, although they hardly share any words. Both "
        "models agree on each of these pairs.",
        "tables": [_table("The pairs", pd.DataFrame(names | {"what they share": good["shared"]}))],
    }


def show_quotes(songs, lines, checks):
    print("He quotes himself", flush=True)
    links = load_links(songs, lines)
    luck = pd.DataFrame({"share": [f"{links.attrs['luck']:.0%}"]})
    links = add_verdicts(links, songs, lines, load_lyrics())
    draw_quotes(links, songs, lines)
    checks += [
        _table("Callbacks that people have written about", score_known(links, songs)),
        _table("Quotes that luck would explain, at the most", luck),
    ]
    text, tables = "An arc leads from each song to the older ones it calls back to. ", {}
    if links["answered"].any():
        text += "A quote counts if both models say that he means it."
        by_album, change = quote_facts.quotes_by_album(links, songs, lines)
        tables = {
            "The songs he quotes most": quote_facts.most_quoted(links, songs),
            "The albums he names": quote_facts.named_albums(links),
            "Phrases he can't let go of": quote_facts.lasting_phrases(links, songs),
            "Quotes of older songs, album by album": by_album,
            "Does he do it more and more?": _name_rows(change, "quotes of older songs"),
        }
    else:
        text += "So far, it has the callbacks that others have written about. The rest needs the "
        text += "answers from Colab."
    tables["The songs he wrote twice"] = quote_facts.rewritten(links, songs)
    return {
        "title": "He quotes himself",
        "text": text,
        "picture": "quotes.html",
        "tables": [_table(name, table) for name, table in tables.items()],
    }


def show_speed(songs, lines, about, checks):
    print("Fast beat or fast mouth?", flush=True)
    timed = time_lines(songs, lines)
    words = pd.read_parquet(PROCESSED / "words.parquet", columns=["song_id", "start", "ad_lib"])
    tempos = find_tempos(timed, words[~words["ad_lib"]].dropna(subset="start"))
    speed = add_tempo(measure(timed), tempos)
    speed.to_parquet(PROCESSED / "speed.parquet", index=False)
    draw_speed(speed, songs)
    checks += [
        _table("Our counts against published ones", score_records(songs, timed)),
        _table("Tempos that AcousticBrainz agrees with", pd.DataFrame([score_tempos(tempos)])),
    ]
    tables = {
        "Syllables per second, album by album": speed_facts.speed_by_album(speed, songs),
        "His fastest songs, in syllables per second": speed_facts.fastest_songs(speed, songs),
        "When is he faster? In syllables per second": _name_rows(
            speed_facts.compare_speeds(speed, songs), "he is faster"
        ),
        "Where in a song are his fastest 15 seconds?": _name_rows(
            speed_facts.find_fastest_part(speed, songs, timed), "third"
        ),
    }
    if about:
        moods = speed_facts.by_mood(timed, about[0])
        tables["How much faster is he in each mood, next to the rest of the song?"] = _name_rows(
            moods.map("{:.0%}".format, na_action="ignore").assign(songs=moods["songs"]), "mood"
        )
    return {
        "title": "Fast beat or fast mouth?",
        "text": "How many syllables he raps per second, and how many he fits into a beat. Only "
        "lines count that are surely his.",
        "picture": "speed.html",
        "tables": [_table(name, table) for name, table in tables.items()],
    }


def show_crowd(songs, lines, about, checks):
    print("What the crowd picked", flush=True)
    crowd = build_crowd(songs)
    crowd.to_parquet(PROCESSED / "crowd.parquet", index=False)
    draw_crowd(crowd, songs)
    found = pd.DataFrame(score_crowd(crowd, songs).items(), columns=["check", "result"])
    checks.append(_table("Do the plays agree with charts, sales and records?", found))
    features = crowd_facts.find_features(songs, lines, *about)
    lasting = crowd_facts.what_lasts(features, crowd, songs)
    tables = {
        "Never a single, but sold millions in the US": crowd_facts.never_singles(crowd, songs),
        "The songs that people play again and again": crowd_facts.on_repeat(crowd, songs),
        "What makes a song last?": _name_rows(lasting, "songs with more of this"),
    }
    if about:
        tables["Love this hit? Try this deep cut"] = crowd_facts.deep_cuts(crowd, songs, about[0])
    return {
        "title": "If the crowd had picked the singles",
        "text": "Which songs people really play, next to the ones that were released as singles.",
        "picture": "crowd.html",
        "tables": [_table(name, table) for name, table in tables.items()],
    }


def show_game(rounds, checks):
    print("Odd one out", flush=True)
    draw_game(rounds)
    checks += [
        _table("The models at both games. Luck is 25%", score_games(rounds), True),
        _table("Which topics can they tell apart?", score_topics_by_game(rounds), True),
    ]
    return {
        "title": "Odd one out",
        "text": f"Can you beat {' and '.join(MODELS)}? Three of the four verses are about the same "
        "kind of thing.",
        "picture": "game.html",
        "tables": [],
    }


def _name_rows(table, name):
    return table.rename_axis(name).reset_index()


def _table(title, table, index=False):
    """A table for the page, with every value as text. `index` says whether its rows have names."""
    table = table.reset_index() if index else table
    columns = {name: _to_text(name, table[name].tolist()) for name in table}
    return {
        "title": title,
        "columns": ["" if str(name) in ("index", "level_0", "level_1") else name for name in table],
        "rows": [list(row) for row in zip(*columns.values(), strict=True)],
    }


def _to_text(name, values):
    """The values of a column as text. Its numbers get none, one or two decimals, as they need."""
    numbers = [value for value in values if isinstance(value, float) and not pd.isna(value)]
    decimals = max([_count_decimals(value) for value in numbers], default=0)

    def say(value):
        if isinstance(value, bool | np.bool_):
            return "yes" if value else "no"
        if pd.isna(value):
            return ""
        if isinstance(value, float):
            return f"{value:.0%}" if name in SHARES else f"{value:,.{decimals}f}"
        return str(value)

    return [say(value) for value in values]


def _count_decimals(value):
    return next((n for n in (0, 1) if value == round(value, n)), 2)
