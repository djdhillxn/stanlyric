"""Draws pages: single files that open in any browser."""

import json
from pathlib import Path

from stan.paths import EXPORT

DOTS = Path(__file__).with_name("dots.html")  # a dot for each song, with two axes


def draw(page, data, name):
    """Put data into an HTML file, and save it in data/export as a file that works anywhere."""
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", r"<\/")
    EXPORT.mkdir(parents=True, exist_ok=True)
    (EXPORT / f"{name}.html").write_text(page.read_text().replace("__DATA__", text))
