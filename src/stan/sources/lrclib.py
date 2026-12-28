"""Lyrics with line timestamps from LRCLIB (open API, no key)."""

from stan.paths import RAW
from stan.sources.client import JsonClient


def make_client(refresh=False):
    return JsonClient("https://lrclib.net/api/", RAW / "lrclib", min_interval=0.25, refresh=refresh)


def search(client, title, artist):
    """Up to 20 versions of a song. Each has its text, duration and album."""
    return client.get("search", track_name=title, artist_name=artist)


def entry(client, id):
    """The version with this number on LRCLIB."""
    return client.get(f"get/{id}")
