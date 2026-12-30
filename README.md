# Stan

A data-driven story of Eminem's lyrics from 1996 to 2026: what he raps about, how he raps it, and
who he raps with.

- [Project plan](docs/PLAN.md), and [ideas for later](docs/IDEAS.md)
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

Some questions need someone who can read: who performs which part of a song, what is it about, and
which lines call back to an older song? Open models answer them on Google Colab. No API key is
needed, and there is nothing to upload by hand. You need the
[Google Drive app](https://www.google.com/drive/download/) and a Colab plan with an A100.

1. Put everything in the `stan` folder of your Google Drive, and open the notebook. The first time,
   macOS asks whether your terminal may use Google Drive. Allow it:

   ```bash
   python -m stan send
   ```

2. In the notebook, choose **Runtime > Run all**, and allow access to your Drive. It does the rest,
   and ends the session when it's done. If the session drops, choose **Run all** again.

3. Bring the answers home. This builds every table and picture, and opens one page with all of it:

   ```bash
   python -m stan get
   ```

Keep the `stan` folder private: it has lyrics in it, and vectors that could be turned back into
lyrics.

## See what we found

`python -m stan get` ends with a page that has everything, `data/export/index.html`. You can build
it again at any time. Without the answers from Colab, it has the parts that don't need them:

```bash
python -m stan build
```

| Part | What it shows |
|---|---|
| What his songs are about | A map where songs about similar things lie close together, and the topics of his verses |
| Same song, different words | Pairs of songs that say the same thing without sharing words |
| He quotes himself | Which songs call back to older ones, and what for |
| Fast beat or fast mouth? | How fast he raps, and how much of that is the beat |
| If the crowd had picked the singles | Which songs people really play |
| Odd one out | A game: which of four verses is about something else? |
| How far to trust all this | How every part did in its test |

The [plan](docs/PLAN.md) says how it all works. Each picture is also a file of its own in
`data/export`, without any lyrics.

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
