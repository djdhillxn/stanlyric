"""Track lists, credits and guest appearances from English Wikipedia."""

import io
import re

import pandas as pd

from stan.paths import RAW
from stan.sources.client import JsonClient


def make_client(refresh=False):
    return JsonClient(
        "https://en.wikipedia.org/w/api.php", RAW / "wikipedia", min_interval=1.0, refresh=refresh
    )


def song_tables(client, page):
    """Every row of every table on a page that has a "Title" column, as one DataFrame.

    `heading` is that of the section the table is in, such as "Promotional singles".
    """
    reply = client.get(
        "",
        action="parse",
        page=page,
        prop="text|revid",
        format="json",
        formatversion=2,
        redirects=1,
    )
    markup = re.sub(r"<sup\b.*?</sup>", "", reply["parse"]["text"], flags=re.S)  # footnotes
    markup = markup.replace("</li>", "; </li>").replace("<br />", " ")  # keep names apart
    tables = []
    for section in re.split("(?=<h2)", markup):
        heading = re.match("<h2.*?>(.*?)</h2>", section)
        for table in _read_tables(section):
            table.columns = [_flat(column) for column in table.columns]
            if "Title" in table.columns:
                tables.append(table.assign(heading=heading and heading[1]))
    return pd.concat(tables, ignore_index=True)


def _read_tables(section):
    try:
        return pd.read_html(io.StringIO(section), match="Title", flavor="lxml")
    except ValueError:  # there are none
        return []


def _flat(column):
    """Turn a two-row table heading into one name."""
    parts = column if isinstance(column, tuple) else (column,)
    return " ".join(dict.fromkeys(str(part) for part in parts))
