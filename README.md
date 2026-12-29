# Stan

A data-driven story of Eminem's lyrics from 1996 to 2026: what he raps about, how he raps
it, and who he raps with, and whether the data agrees with what his fans believe.

- [Project plan](docs/PLAN.md)
- [Fan beliefs, written before any results](docs/fan_priors.md)
- [Data card: what is in the corpus and how far to trust it](docs/data_card.md)

## Setup

You need [Conda](https://docs.conda.io/). Create the `stan` environment with Python 3.12 and
install the package:

```bash
conda create -n stan python=3.12 -y
conda activate stan
pip install -e ".[dev]"
```

Turn on the commit check, which stops lyrics and other data files from being committed:

```bash
git config core.hooksPath .githooks
```

## Build the corpus

```bash
python -m stan.corpus
```

This saves tables of 442 songs and 52 skits to `data/processed`: dates, credits, lyrics and
timing, how every word sounds, and the events of his life. The first run takes about half an hour
because MusicBrainz allows one request per second. Later runs reuse the saved responses and take
about half a minute. Add `--refresh` after a new release to fetch everything again.

Lyrics are copyrighted, so they are not in this repository. `data/` is ignored by Git.

## Work out who raps what

Open models on Google Colab split each song into verses, hooks and other sections, and say who
performs them. Songs labeled by hand show how far to trust the models, and so how many more need
checking. No API key is needed.

1. Write the questions for the models:

   ```bash
   python -m stan.sections ask
   ```

2. Open [`run_models.ipynb`](notebooks/run_models.ipynb) in
   [Colab](https://colab.research.google.com) with **File > Upload notebook** and follow its
   steps. It asks both models and saves their answers to the `stan` folder in your Google Drive.
   Copy those files to `data/answers`.

3. Split the 28 trial songs by hand. This opens a page in your browser:

   ```bash
   python -m stan.sections label
   ```

4. See how well each model did:

   ```bash
   python -m stan.sections score
   ```

5. Check the songs most likely to be wrong. This opens the same page, and it is done when 98% of
   lines should name the right performers:

   ```bash
   python -m stan.sections check
   ```

6. Save the result as `data/processed/sections.parquet`:

   ```bash
   python -m stan.sections build
   ```

The labels are saved in `labels/sections.csv`. They hold line numbers and names but no lyrics,
so they belong in Git.

## Search the lyrics

Find a song from a few words that you remember:

```bash
python -m stan.ir search "mom's spaghetti"
```

See how often the search finds the right song:

```bash
python -m stan.ir evaluate
```

Write the two files that the search on the portfolio page needs:

```bash
python -m stan.ir export --output-dir ../djdhillxn.github.io/assets/json/stanlyric
```

The lyrics can't be read back from those files. They place words in blocks of about eight lines and
show at most three words in a row. The export checks this before it saves anything.

## Work on it

```bash
pytest
```

```bash
ruff check
```

The audit notebook runs with the `stan` Conda environment, and `run_models.ipynb` on Colab.

## StanLyric

This repo used to hold StanLyric, a lyric search and topic modeling project covering many
artists. Its last version is
[in the history](../../tree/8c97a648c64987b66b200c36592416e74fbd51b8).
