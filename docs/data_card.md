# Data card

What is in the Stan corpus, where it comes from, and how far to trust it. Numbers are from
the build on 2026-12-24. The [audit notebook](../notebooks/01_corpus_audit.ipynb) recomputes
the coverage figures.

## At a glance

| | Songs | With lyrics | With line timing | With word timing |
|---|---|---|---|---|
| Studio albums and their bonus tracks | 222 | 100% | 98.2% | 45.0% |
| D12 and Bad Meets Evil albums | 56 | 100% | 76.8% | 14.3% |
| Other songs he leads | 48 | 89.6% | 85.4% | 27.1% |
| Guest verses | 116 | 93.1% | 81.9% | 38.8% |
| **All** | **442** | **97.1%** | **89.8%** | **37.6%** |

The songs run from *Infinite* (November 1996) to a guest verse on IDK's *WELCOME* (November
2026) and hold about 366,000 words, counting everyone on each song. Another 52 skits are
listed but have no lyrics.

## What counts

- **Albums** are taken track by track from exact MusicBrainz releases, including deluxe and
  expanded editions.
- **Any other song** counts if an official release credits Eminem or Bad Meets Evil and
  Wikipedia lists it too.
- **Decisions made by hand** are in [`scope.toml`](../src/stan/corpus/scope.toml), each with
  its reason: 16 songs added, 15 left out and 16 details corrected.
- **Left out:** leaks, unreleased songs, bootlegs, mash-ups, concerts, and remixes that only
  repeat the original's words. The 199 tracks that only MusicBrainz lists are saved in
  `left_out.parquet` for a second look.

## Sources

| Source | Used for |
|---|---|
| [MusicBrainz](https://musicbrainz.org) | Track lists, release dates, credits |
| [Wikipedia](https://en.wikipedia.org) | Confirming songs; guests and producers MusicBrainz lacks |
| [LRCLIB](https://lrclib.net) | Lyrics and timing |

Every response is saved in `data/raw`, so a rebuild takes seconds. A full refresh takes about
half an hour because MusicBrainz allows one request per second.

## Tables

All in `data/processed`, joined by `song_id`.

| Table | One row per | Columns |
|---|---|---|
| `songs` | Song or skit | Title, artist, guests, tier, album, disc, track, release date, year, length, skit flag, MusicBrainz ID, vocalists, producers, writers, samples |
| `lyrics` | Song with lyrics | Text, word count, whether it has line and word timing, LRCLIB ID, how many versions LRCLIB has and how many share this text |
| `lines` | Timed line | Start, end, text |
| `words` | Timed word | Line number, start, text |
| `left_out` | Track only MusicBrainz lists | Title, performers, release, date |

- `tier` is 1 for studio albums, 2 for other songs he leads (including D12 and Bad Meets
  Evil), and 3 for songs led by someone else.
- `release_date` is the first official release. It is shorter than a full date when the day
  or month is unknown.
- `artist` is whoever the song is credited to first, so Eminem is under `guests` in tier 3.
- A line ends when the next one starts or the vocals pause.

## How a version is chosen

A search on LRCLIB returns up to 20 versions of a song, and most songs reach that limit. The
code in [`lyrics.py`](../src/stan/corpus/lyrics.py) picks one:

1. Keep texts that at least one version of the official length (within 3 seconds) uses.
2. Drop fragments and other songs filed under the wrong title.
3. Drop censored texts. For *Love the Way You Lie*, 19 of 20 versions are censored.
4. Prefer a version whose timing covers the whole text and fits its length.
5. Then prefer the longest text that at least two versions share.

## Checks

| Check | Result |
|---|---|
| Text against the old StanLyric corpus | 63 songs compared; a median 95% of words match in both directions |
| Fastest 15 seconds of *Rap God* | 100 words, against 97 published by Guinness |
| Fastest 30 seconds of *Godzilla* | 217 words from line timing, against 225 |
| Release years against Wikipedia's singles page | 274 of 302 match; the other 28 are one year apart, mostly because it lists the single's year |
| Wikipedia's track lists | Every title is in the table or accounted for |
| Songs that share more than 15% of their five-word runs | Four pairs, all genuine reworkings (see below) |

## Known problems

- **13 songs have no lyrics** on LRCLIB: *Any Man*, *Front Page*, *Freestyle* (DJ Kay Slay),
  *Fuck Off*, *Get Back*, *Green and Gold*, *I Remember*, *I'm Gone*, *Microphone Autopsy*,
  *My Ballz*, *No More to Say*, *Pistol Poppin'* and *What the Beat*.
- **32 songs have no usable timing**, including all 10 on *The Underground EP*. Four are
  album songs: *313*, *No One's Iller*, *One Shot 2 Shot* and *When the Music Stops*.
- ***The Anthem* is a fragment** of 172 words.
- **Two songs exist only in censored form:** *Bad Influence* (29 words with asterisks) and
  *The Warning* (10). Count `f***` as swearing when measuring profanity.
- **Some words repeat across songs.** *'97 Bonnie & Clyde* reworks *Just the Two of Us*,
  *Bad Influence* reuses the *Hazardous Youth* verse, the *Shake That* remix shares its hook,
  and *Hustlers & Hardcore* shares lines with *Hellbound*.
- **No verse labels.** A few texts have headers such as "[Chorus]", but most don't say who
  raps what. That is phase 2.
- **Credits are uneven.** Producers are known for 82% of songs and writers for 62%. Writers
  are weakest on *Relapse* (17%), *The Marshall Mathers LP 2* (24%) and *Hell: The Sequel*
  (18%).
- **17 release dates lack a day**, and two songs that were never on an official album have no
  album name.
- **Lyrics are transcribed by volunteers.** Expect small mishearings.

## Use

Lyrics are copyrighted. They stay on this computer, Git ignores them, and nothing published
from this project includes them beyond short quotes. The site and notebooks use derived
numbers only.

To add a new album, put its MusicBrainz release in `scope.toml` and run
`uv run python -m stan.corpus --refresh`.
