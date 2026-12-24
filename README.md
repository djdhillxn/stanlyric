# Stan

A data-driven story of Eminem's lyrics from 1996 to 2026: what he raps about, how he raps
it, and who he raps with, and whether the data agrees with what his fans believe.

- [Project plan](docs/PLAN.md)
- [Fan beliefs, written before any results](docs/fan_priors.md)
- [Data card: what is in the corpus and how far to trust it](docs/data_card.md)

## Setup

You need [uv](https://docs.astral.sh/uv/). It installs the right Python version for you.

```bash
uv sync
```

Turn on the commit check, which stops lyrics and other data files from being committed:

```bash
git config core.hooksPath .githooks
```

## Build the corpus

```bash
uv run python -m stan.corpus
```

This saves 442 songs with their dates, credits, lyrics and timing to `data/processed`. The
first run takes about half an hour because MusicBrainz allows one request per second. Later
runs reuse the saved responses and take seconds. Add `--refresh` after a new release to
fetch everything again.

Lyrics are copyrighted, so they are not in this repository. `data/` is ignored by Git.

## Work on it

```bash
uv run pytest
```

```bash
uv run ruff check
```

The notebooks run with the Python in `.venv`.

## StanLyric

This repo used to hold StanLyric, a lyric search and topic modeling project covering many
artists. Its last version is
[in the history](../../tree/8c97a648c64987b66b200c36592416e74fbd51b8).
