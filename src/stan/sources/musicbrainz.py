"""Discography data from MusicBrainz (open data, at most one request per second)."""

from stan.paths import RAW
from stan.sources.client import JsonClient
from stan.text import plain

EMINEM = "b95ce3ff-3d05-4e87-9e01-c97b66af13d4"
D12 = "9ab19acf-06d9-4c92-bd5a-8c945488d45b"
BAD_MEETS_EVIL = "87f27b14-cbd0-44ea-93a3-6fead5cb45e7"


def make_client(refresh=False):
    return JsonClient(
        "https://musicbrainz.org/ws/2/", RAW / "musicbrainz", min_interval=1.1, refresh=refresh
    )


def official_releases(client, **artist):
    """Every official release with its track list.

    Pass `artist=<id>` for an artist's own releases, or `track_artist=<id>` for other people's
    releases that credit the artist on a track. Pages hold up to 500 tracks, so the number of
    releases per page varies.
    """
    releases, total = [], 1
    while len(releases) < total:
        page = client.get(
            "release",
            **artist,
            status="official",
            inc="recordings+artist-credits+release-groups",
            fmt="json",
            limit=100,
            offset=len(releases),
        )
        if not page["releases"]:
            break
        total = page["release-count"]
        releases += page["releases"]
    return releases


def recording_details(client, recording_id):
    """Who made a recording, what it samples, its ISRC codes, and official links to stream it."""
    recording = client.get(
        f"recording/{recording_id}",
        inc="artist-credits+isrcs+artist-rels+recording-rels+url-rels+work-rels+work-level-rels",
        fmt="json",
    )
    relations = recording["relations"]
    works = [relation["work"] for relation in relations if relation["target-type"] == "work"]
    writing = [relation for work in works for relation in work.get("relations", [])]
    sampled = [
        relation["recording"]
        for relation in relations
        if relation["type"] == "samples material" and relation["direction"] == "forward"
    ]
    return {
        "vocalists": _names(relations, {"vocal"}),
        "producers": _names(relations, {"producer"}),
        "writers": _names(writing, {"writer", "composer", "lyricist"}),
        "samples": [
            plain(f"{credit_text(source['artist-credit'])} - {source['title']}")
            for source in sampled
        ],
        "isrcs": recording["isrcs"],
        "links": [
            relation["url"]["resource"]
            for relation in relations
            if relation["type"] in {"streaming", "free streaming"} and not relation["ended"]
        ],
    }


def credit_text(credit):
    """An artist credit as printed, such as 'Eminem feat. Dido'."""
    return "".join(part["name"] + part["joinphrase"] for part in credit)


def _names(relations, kinds):
    names = [plain(r["artist"]["name"]) for r in relations if r["type"] in kinds]
    return list(dict.fromkeys(names))
