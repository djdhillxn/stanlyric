# Stan

A data-driven story of Eminem's lyrics from 1996 to 2026: what he raps about, how he raps
it, and who he raps with, and whether the data agrees with what his fans believe.

- [Project plan](docs/PLAN.md), and [ideas for later](docs/IDEAS.md)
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

## Ask the open models

Two questions need someone who can read: who performs which part of a song, and what is it about?
Open models answer both on Google Colab, in one run. No API key is needed.

1. Write the questions to `data/jobs`:

   ```bash
   python -m stan.sections ask
   ```

   ```bash
   python -m stan.meaning ask
   ```

   ```bash
   python -m stan.ir ask
   ```

   The questions about quotes come from comparing every two songs, which takes about a minute:

   ```bash
   python -m stan.quotes build
   ```

2. Open [`run_models.ipynb`](notebooks/run_models.ipynb) in
   [Colab](https://colab.research.google.com) with **File > Upload notebook** and follow its
   steps. When it asks for files, give it everything in `data/jobs`.

3. Copy everything from the `stan` folder in your Google Drive to `data/answers`. Keep it private:
   some of it could be turned back into lyrics.

## Work out who raps what

The models split each song into verses, hooks and other sections, and say who performs them. Songs
labeled by hand show how far to trust the models, and so how many more need checking.

1. Split the 28 trial songs by hand. This opens a page in your browser. It doesn't need the models'
   answers, so you can start any time:

   ```bash
   python -m stan.sections label
   ```

2. See how well each model did:

   ```bash
   python -m stan.sections score
   ```

3. Check the songs most likely to be wrong. This opens the same page, and it is done when 98% of
   lines should name the right performers:

   ```bash
   python -m stan.sections check
   ```

4. Save the result as `data/processed/sections.parquet`. This works before the checking is done too,
   and the next part needs it to find his verses in songs with guests:

   ```bash
   python -m stan.sections build
   ```

## Find out what the songs are about

The models describe every song in plain sentences, one for each passage of about eight lines. From
those come the topics, a map of his songs, and pairs that say the same thing in different words.

1. Put it all together, and sort his passages into topics in three ways:

   ```bash
   python -m stan.meaning build
   ```

2. See how good the descriptions, the vectors and the topics are. The [plan](docs/PLAN.md) has the
   marks to beat:

   ```bash
   python -m stan.meaning score
   ```

3. Play odd one out: which of four verses is about something else? It shows whether the topics mean
   anything, so play before you study them. This opens a page in your browser, and the models get
   the same rounds in `data/jobs/game.jsonl`:

   ```bash
   python -m stan.meaning game
   ```

4. Go over 100 passages by hand. This opens a page in your browser. First you say what a passage is
   about, then you mark what the models got wrong. After that, `score` shows how often they are
   right:

   ```bash
   python -m stan.meaning label
   ```

5. Draw the map. It is a single file, `data/export/map.html`, that opens in any browser:

   ```bash
   python -m stan.meaning map
   ```

6. Say which pairs of songs belong together. Half of them are random. Do this before the next step,
   which gives away the ones that aren't:

   ```bash
   python -m stan.meaning quiz
   ```

7. List the pairs, and ask the models what the two songs share. The questions are in
   `data/jobs/pairs.jsonl`. Run the notebook again with that file and those on the game and the
   quotes, copy the `stan` folder over once more, and repeat this step:

   ```bash
   python -m stan.meaning pairs
   ```

Everything you say by hand is saved in `labels/`. Those files hold line numbers, names, themes and
the models' sentences, but no lyrics, so they belong in Git.

## Quotes, speed and the crowd

Three more parts look at single songs: where he quotes himself, how fast he raps and on what beat,
and which songs people play. The [plan](docs/PHASE5.md) says how they work.

1. Compare every two songs, measure the speed and tempo of each, and put together the plays, singles
   and awards. This works before the models have answered. Do the first two again once
   `stan.sections build` has worked out who raps what, so that songs with guests count too:

   ```bash
   python -m stan.quotes build
   ```

   ```bash
   python -m stan.speed build
   ```

   ```bash
   python -m stan.crowd build
   ```

2. Test each of them. What the first two say about him stays hidden until the
   [beliefs](docs/fan_priors.md) are locked:

   ```bash
   python -m stan.quotes score
   ```

   ```bash
   python -m stan.speed score
   ```

   ```bash
   python -m stan.crowd score
   ```

3. Once the beliefs are locked, go over the quotes. This opens a page with both passages side by
   side, the strongest ones first. The first 60 are enough:

   ```bash
   python -m stan.quotes label
   ```

4. Draw the pictures. Each is a single file in `data/export` that opens in any browser. Only the
   last one works before the beliefs are locked:

   ```bash
   python -m stan.quotes draw
   ```

   ```bash
   python -m stan.speed draw
   ```

   ```bash
   python -m stan.crowd draw
   ```

## Search the lyrics

Find a song from a few words that you remember:

```bash
python -m stan.ir search "mom's spaghetti"
```

See how often the search finds the right song, from its words alone and with what the songs are
about:

```bash
python -m stan.ir evaluate
```

Write the files that the search on the portfolio page needs:

```bash
python -m stan.ir export --output-dir ../djdhillxn.github.io/assets/json/stanlyric
```

The lyrics can't be read back from those files. They place words in blocks of about eight lines and
show at most three words in a row. Our sentences about the songs repeat at most five. The export
checks both before it saves anything. The [data card](docs/data_card.md#files-for-the-portfolio)
says what is in each file.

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
