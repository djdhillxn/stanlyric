"""Puts the links together: found once, and kept until the lyrics change."""

import pandas as pd

from stan.paths import PROCESSED
from stan.quotes.links import find_links, load_others
from stan.quotes.score import score_luck
from stan.sections.performers import HIM, find_performers


def load_links(songs, lines):
    """Every link, and whether he performs all of its lines. Finding them takes a minute or two.

    `attrs["luck"]` is the share of the quotes that luck would explain at the most.
    """
    path, words = (PROCESSED / f"{name}.parquet" for name in ("quotes", "words"))
    if not path.exists() or path.stat().st_mtime < words.stat().st_mtime:
        others = load_others()
        links = find_links(songs, lines, others)
        links.attrs["luck"] = float(score_luck(links, lines, others))
        links.to_parquet(path, index=False)
    links = pd.read_parquet(path)

    his = find_performers(songs, lines).map(lambda people: HIM in people)
    his = set(zip(lines["song_id"][his], lines["line"][his], strict=True))
    links["his"] = [
        his.issuperset((link.newer, line) for line in link.newer_lines)
        and his.issuperset((link.older, line) for line in link.older_lines)
        for link in links.itertuples()
    ]
    return links
