"""Builds the song table: every song in scope with its album, date and credits.

MusicBrainz supplies the data and Wikipedia confirms it. `scope.toml` names the albums and
records the decisions made by hand where the two disagree.
"""

import re
import tomllib
import unicodedata
from pathlib import Path

import pandas as pd

from stan.sources import musicbrainz, wikipedia
from stan.text import plain

SCOPE = tomllib.loads((Path(__file__).parent / "scope.toml").read_text())
OURS = {musicbrainz.EMINEM, musicbrainz.BAD_MEETS_EVIL, musicbrainz.D12}

# Mixtapes, DJ mixes, mash-ups and concerts are left out, even when marked official.
STUDIO_KINDS = {"Album", "EP", "Single", "Compilation", "Soundtrack"}

# Text in brackets is ignored when matching titles, unless it marks a different recording.
BRACKETS = re.compile(r"[(\[{]([^)\]}]*)[)\]}]")
DISTINCT = re.compile(
    r"\b(remix|mix|version|edition|part|pt|intro|interlude|outro"
    r"|instrumental|a ?cap+ella|live|radio|edit|demo|video)\b"
)

# These repeat a song's words or have none, so they are not songs of their own.
ALTERNATE = re.compile(
    r"\b(?:instrumental|a ?cap+ella|live|radio|edit|clean|demo|video|single version)\b", re.I
)
PRESSING = re.compile(r" \((?:street|explicit|detrimental)\)$")

COLUMNS = [
    "key",
    "title",
    "performers",
    "lead_id",
    "tier",
    "album",
    "release_date",
    "is_skit",
    "seconds",
    "recording_id",
]


def core_title(title):
    """The title without bracketed extras, except those that mark a different recording."""
    kept = BRACKETS.sub(lambda m: m[0] if DISTINCT.search(m[1].lower()) else " ", title)
    return kept.strip() or title


def song_key(title):
    """Reduce a title to a form that matches across editions and sources."""
    text = unicodedata.normalize("NFKD", title).lower()
    kept = re.sub(r"\bpt\b", "part", core_title(text))
    kept = re.sub(r"\bii\b", "2", kept).replace("&", "and")
    return re.sub(r"[^a-z0-9]+", "", kept)


def build_songs(refresh=False):
    """Return the song table, and the songs left out because only MusicBrainz lists them."""
    client = musicbrainz.make_client(refresh)
    tracks = load_tracks(client)
    listed = load_listed(wikipedia.make_client(refresh))
    albums = album_songs(tracks, listed)
    others, left_out = other_songs(tracks, listed)
    songs = _correct(pd.concat([albums, others], ignore_index=True))
    songs = _name_guests(songs, listed)
    details = [musicbrainz.recording_details(client, id) for id in songs["recording_id"]]
    songs = songs.join(pd.DataFrame(details))
    for role, column in (("producers", "Producer(s)"), ("writers", "Writer(s)")):
        songs[role] = _fill(songs[role], songs["key"].map(_listed_people(listed, column)))
    for role in ("guests", "vocalists", "producers", "writers"):
        songs[role] = songs[role].map(_usual_names)
    songs["performers"] = [_everyone(song) for song in songs.itertuples()]

    whole_numbers = {"seconds": "Int64", "disc": "Int64", "track": "Int64"}
    songs = songs.round({"seconds": 0}).astype(whole_numbers)
    songs["year"] = songs["release_date"].str[:4].astype(int)
    shelf = songs["album"].where(songs["track"].notna(), songs["artist"])
    songs.insert(0, "song_id", shelf.map(_slug) + "/" + songs["title"].map(_slug))
    return songs.drop(columns=["key", "lead_id"]), left_out


# ---- Loading ----


def load_tracks(client):
    """One row per track on every official release by, or featuring, Eminem and his groups."""
    rows = {}
    for artist in OURS:
        for role in ("artist", "track_artist"):
            for release in musicbrainz.official_releases(client, **{role: artist}):
                if release["id"] not in SCOPE["ignore_releases"]:
                    rows.update((row["track_id"], row) for row in _track_rows(release))
    tracks = pd.DataFrame(rows.values()).sort_values("track_id", ignore_index=True)
    tracks["key"] = tracks["title"].map(song_key)
    tracks["alternate"] = (tracks["title"] + " " + tracks["note"]).str.contains(ALTERNATE)
    return tracks


def _track_rows(release):
    group = release["release-group"]
    kinds = {group["primary-type"], *group["secondary-types"]}
    # January 1 and December 31 are almost always stand-ins for an unknown day.
    date = re.sub(r"-(01-01|12-31)$", "", release.get("date") or "")
    for disc in release["media"]:
        for track in disc.get("tracks", []):
            recording = track["recording"]
            credit = max(track["artist-credit"], recording["artist-credit"], key=len)
            yield {
                "track_id": track["id"],
                "release_id": release["id"],
                "release_title": plain(release["title"]),
                "release_date": date,
                "studio": kinds <= STUDIO_KINDS,
                "disc": disc["position"],
                "track": track["position"],
                "title": PRESSING.sub("", plain(track["title"])),
                "note": recording["disambiguation"],
                "performers": tuple(plain(part["artist"]["name"]) for part in credit),
                "lead_id": credit[0]["artist"]["id"],
                "artist_ids": {p["artist"]["id"] for p in credit},
                "seconds": track["length"] and round(track["length"] / 1000),
                "recording_id": recording["id"],
            }


def load_listed(client):
    """Every song title on the Wikipedia pages named in the scope file."""
    pages = SCOPE["wikipedia_pages"] + [a["wikipedia"] for a in SCOPE["albums"] if "wikipedia" in a]
    tables = [wikipedia.song_tables(client, page).assign(page=page) for page in pages]
    listed = pd.concat(tables, ignore_index=True)
    listed = listed[listed["Title"].str.contains('"', na=False)]
    listed = listed[~listed["Title"].str.contains("Unreleased")]
    return listed.assign(key=listed["Title"].map(_unquoted).map(song_key))


def _unquoted(cell):
    """Turn '"Stan" (featuring Dido)' into 'Stan (featuring Dido)'."""
    return re.sub(r'^[^"]*"(.+?)"(?=[\s(\[{]|$)', r"\1", cell)


# ---- Choosing songs ----


def album_songs(tracks, listed):
    """Every song on the albums in the scope file, listed under the first album that has it."""
    editions = [
        tracks[tracks["release_id"] == release]
        .sort_values(["disc", "track"])
        .assign(album=album["title"], tier=album["tier"])
        for album in SCOPE["albums"]
        for release in album["releases"]
    ]
    songs = pd.concat(editions)
    songs = songs[~songs["alternate"]]
    songs["is_skit"] = _is_skit(songs, listed)
    # Skits reuse the titles of songs and of each other, so keep them apart.
    songs.loc[songs["is_skit"], "key"] += "skit"
    repeated = songs.duplicated(["key", "album"]) | (songs.duplicated("key") & ~songs["is_skit"])
    songs = songs[~repeated]

    # A single can come out before its album, and an odd pressing can misspell a title.
    named_skit = tracks["title"].str.contains("skit", case=False)
    ours = tracks[_credits_any(tracks, OURS) & tracks["studio"] & ~named_skit]
    same_song = ours.groupby(["key", "lead_id"])
    titles = same_song["title"].agg(lambda title: title.mode()[0]).rename("usual_title")
    exact = ours[ours["release_date"].str.len() == 10]
    dates = exact.groupby(["key", "lead_id"])["release_date"].min().rename("first_date")
    songs = songs.join(titles, on=["key", "lead_id"]).join(dates, on=["key", "lead_id"])
    songs["title"] = songs["usual_title"].fillna(songs["title"])
    songs["release_date"] = songs[["release_date", "first_date"]].min(axis=1)
    return songs[COLUMNS + ["disc", "track"]]


def _is_skit(songs, listed):
    """Skits are labeled by either source, named in the scope file, or short interludes."""
    pages = {album["title"]: album.get("wikipedia") for album in SCOPE["albums"]}
    labels = listed["Title"].str.contains("skit", case=False)
    # A title can be both a skit and a song on one album. Trust MusicBrainz's label for those.
    only_skits = labels.groupby([listed["page"], listed["key"]]).all()
    on_page = pd.MultiIndex.from_arrays([songs["album"].map(pages), songs["key"]])
    text = songs["title"] + " " + songs["note"]
    interlude = text.str.contains("intro|interlude|outro", case=False) & (songs["seconds"] < 100)
    return (
        text.str.contains("skit", case=False)
        | on_page.isin(only_skits.index[only_skits])
        | songs["title"].isin(SCOPE["skits"])
        | interlude
    )


def other_songs(tracks, listed):
    """Songs from outside the albums that both sources list, or that the scope file includes.

    Also returns the songs left out because only MusicBrainz lists them.
    """
    album_releases = {release for album in SCOPE["albums"] for release in album["releases"]}
    on_albums = set(tracks.loc[tracks["release_id"].isin(album_releases), "key"])
    excluded = {song_key(song["title"]) for song in SCOPE["exclude"]}
    found = tracks[
        _credits_any(tracks, {musicbrainz.EMINEM, musicbrainz.BAD_MEETS_EVIL})
        & tracks["studio"]
        & ~tracks["alternate"]
        & ~tracks["key"].isin(on_albums | excluded)
    ]
    by_hand = _included(tracks)
    confirmed = found[found["key"].isin(listed["key"]) & ~found["key"].isin(by_hand["key"])]

    songs = _one_row_each(pd.concat([confirmed, by_hand]))
    tier = songs["lead_id"].isin(OURS).map({True: 2, False: 3})
    left_out = _one_row_each(found[~found["key"].isin(songs["key"])])
    return songs.assign(tier=tier, is_skit=False)[COLUMNS], left_out


def _credits_any(tracks, artists):
    return ~tracks["artist_ids"].map(artists.isdisjoint)


def _included(tracks):
    """Tracks of the songs the scope file includes by title and artist."""
    names = tracks["performers"].map(" ".join)
    chosen = pd.Series(False, index=tracks.index)
    for song in SCOPE["include"]:
        same_title = tracks["key"] == song_key(song["title"])
        chosen |= same_title & names.str.contains(song["artist"], regex=False)
    return tracks[chosen]


def _one_row_each(tracks):
    rows = [_describe(group).to_dict() | {"key": key} for key, group in tracks.groupby("key")]
    return pd.DataFrame(rows)


def _describe(tracks):
    """Describe a song in one row, using its most common credit and its first release."""
    lead = tracks["lead_id"].mode()[0]
    usual = tracks[tracks["lead_id"] == lead]
    date = _first_date(tracks["release_date"])
    return pd.Series(
        {
            "title": usual["title"].mode()[0],
            "performers": usual["performers"].mode()[0],
            "lead_id": lead,
            "album": tracks.loc[tracks["release_date"] == date, "release_title"].iloc[0],
            "release_date": date,
            "seconds": usual["seconds"].median(),
            "recording_id": usual["recording_id"].mode()[0],
        }
    )


def _first_date(dates):
    """The first year the song appeared, as a full date if any release that year has one."""
    known = [date for date in dates if date]
    if not known:
        return ""
    first_year = min(known)[:4]
    same_year = sorted(date for date in known if date.startswith(first_year))
    return next((date for date in same_year if len(date) == 10), same_year[-1])


# ---- Finishing ----


def _correct(songs):
    """Apply the corrections in the scope file."""
    for fix in SCOPE["corrections"]:
        match = songs["key"] == song_key(fix["title"])
        for column in fix.keys() - {"title", "why"}:
            songs.loc[match, column] = fix[column]
    return songs


def _name_guests(songs, listed):
    """Split performers into artist and guests. Wikipedia fills in when MusicBrainz has none."""
    named = listed["Title"].str.extract(r"\((?:featuring|with) ([^)]+)\)", expand=False).dropna()
    listed_guests = named.groupby(listed["key"]).first().str.split(r", and | and |, ", regex=True)
    songs["artist"] = songs["performers"].str[0]
    songs["guests"] = _fill(songs["performers"].str[1:], songs["key"].map(listed_guests))
    return songs


def _listed_people(listed, column):
    """The people in a column of the Wikipedia album pages, by song."""
    rows = listed.dropna(subset=column)
    cells = rows[column].str.replace(r"\(.*?\)", "", regex=True).str.split(";")
    cells = cells.map(lambda names: [name.strip() for name in names if name.strip()])
    full_names = {}
    for page, names in zip(rows["page"], cells, strict=True):
        for name in names:
            if " " in name:
                surname = re.sub(r",? Jr\.?$", "", name).split()[-1]
                full_names.setdefault((page, surname), name)
    # After someone's first mention, a page often gives only the surname.
    people = [
        [full_names.get((page, name), name) for name in names]
        for page, names in zip(rows["page"], cells, strict=True)
    ]
    return pd.Series(people, index=rows["key"]).groupby(level=0).first()


def _usual_names(people):
    """Swap each alias and legal name for the name used everywhere else."""
    usual = SCOPE["legal_names"] | SCOPE["aliases"]
    return list(dict.fromkeys(usual.get(name, name) for name in people))


def _everyone(song):
    """All the people who may be heard on a song, with rap groups split into their members."""
    members = {(group["name"], group.get("album")): group["members"] for group in SCOPE["groups"]}
    people = []
    for name in [song.artist, *song.guests, *song.vocalists]:
        usual_members = members.get((name, None), [name])
        people += members.get((name, song.album), usual_members)
    return list(dict.fromkeys(people))


def aliases(name):
    """The other names someone goes by."""
    return [alias for alias, usual in SCOPE["aliases"].items() if usual == name]


def _fill(lists, extra):
    """Swap each empty list for the one in `extra`, if there is one."""
    return lists.map(list).where(lists.astype(bool) | extra.isna(), extra)


def _slug(text):
    letters = unicodedata.normalize("NFKD", text.replace("'", "")).encode("ascii", "ignore")
    return re.sub(r"[^a-z0-9]+", "-", letters.decode().lower()).strip("-")
