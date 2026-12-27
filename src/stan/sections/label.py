"""A page on this computer for splitting songs into sections by hand, or checking the models."""

import json
import re
import webbrowser
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import chain, groupby
from pathlib import Path
from threading import Lock

from stan.sections.questions import TRIAL, TYPES
from stan.sections.sheets import SOMEONE_ELSE
from stan.sections.splits import (
    by_line,
    load_labels,
    load_model_splits,
    opinions,
    save_label,
    tidy,
)

PAGE = Path(__file__).with_name("label.html")


def trial_songs(sheets):
    """The trial songs. They start from a rough split, so that no model sways the labels."""
    labels = load_labels(sheets)
    return [_entry(sheets[id], labels, _rough_split(sheets[id])) for id in chain(*TRIAL.values())]


def songs_to_check(sheets):
    """Every song with several performers, starting with those the models are least sure of."""
    labels, splits = load_labels(sheets), load_model_splits(sheets)
    songs = []
    for id, sheet in sheets.items():
        if len(sheet["performers"]) > 1:
            answers = opinions(splits, id)
            start = answers[0][1] if answers else _rough_split(sheet)
            other = {"model": answers[1][0], "sections": answers[1][1]} if answers[1:] else None
            songs.append((_doubt(sheet, answers), _entry(sheet, labels, start, other)))
    return [entry for _, entry in sorted(songs, key=lambda song: -song[0])]


def _doubt(sheet, answers):
    """The share of lines where the first two models disagree on who performs, or one is unsure."""
    if not answers:
        return 1
    lines = zip(*[by_line(split, sheet) for _, split in answers[:2]], strict=True)
    doubtful = [
        not all(s["sure"] for s in line) or line[0]["performers"] != line[-1]["performers"]
        for line in lines
    ]
    return sum(doubtful) / len(doubtful)


def _entry(sheet, labels, start, other=None):
    label = labels.get(sheet["song_id"])
    names = [*sheet["performers"], SOMEONE_ELSE]
    return sheet | {
        "names": names,
        "sections": label or start,
        "saved": label is not None,
        "other": other,
    }


def _rough_split(sheet):
    """Stanzas that come back are hooks, and everything else is a verse."""
    lines = sheet["lines"]
    words = [re.sub(r"\(.*?\)|[^a-z0-9 ]", "", line["text"].lower()).strip() for line in lines]
    seen = Counter(words)
    performers = sheet["performers"] if len(sheet["performers"]) == 1 else []
    sections = []
    for _, stanza in groupby(lines, key=lambda line: line["stanza"]):
        numbers = [line["line"] for line in stanza]
        repeated = sum(seen[words[n - 1]] > 1 for n in numbers) / len(numbers)
        type = "hook" if repeated > 0.5 else "verse"
        section = {"first_line": numbers[0], "type": type, "performers": performers, "sure": True}
        sections.append(section)
    return tidy(sections, sheet)


def serve(load_songs, sheets):
    """Open the page in the browser, and save each song's sections as they come in."""
    saving = Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/":
                self.reply("text/html; charset=utf-8", PAGE.read_bytes())
            elif self.path == "/songs":
                songs = {"types": TYPES, "songs": load_songs(sheets)}
                self.reply("application/json", json.dumps(songs).encode())
            else:
                self.send_error(404)

        def do_POST(self):
            # Other websites can't send this type here, so they can't change the labels.
            if self.headers["Content-Type"] != "application/json":
                return self.send_error(415)
            song = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with saving:
                save_label(sheets[song["song_id"]], song["sections"])
            self.reply("application/json", b"{}")

        def reply(self, type, body):
            self.send_response(200)
            self.send_header("Content-Type", type)
            self.send_header("Content-Length", len(body))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"Label songs at {url}\nPress Ctrl+C here when you're done.")
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print()
