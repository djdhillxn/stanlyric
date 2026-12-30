# Data card

What is in the Stan corpus, where it comes from, and how far to trust it. Numbers are from
the builds on 2026-12-29 and 30. The [audit notebook](../notebooks/01_corpus_audit.ipynb) recomputes
the coverage figures.

## At a glance

| | Songs | With lyrics | With line timing | With word timing |
|---|---|---|---|---|
| Studio albums and their bonus tracks | 222 | 100% | 98.2% | 44.1% |
| D12 and Bad Meets Evil albums | 56 | 100% | 80.4% | 14.3% |
| Other songs he leads | 48 | 89.6% | 85.4% | 27.1% |
| Guest verses | 116 | 93.1% | 81.9% | 38.8% |
| **All** | **442** | **97.1%** | **90.3%** | **37.1%** |

The songs run from *Infinite* (November 1996) to a guest verse on IDK's *WELCOME* (November
2026) and hold about 365,000 words, counting everyone on each song. There are also 52 skits,
which stay out of the rap statistics. 49 of them have words, about 5,300 in all.

## What counts

- **Albums** are taken track by track from exact MusicBrainz releases, including deluxe and
  expanded editions.
- **Any other song** counts if an official release credits Eminem or Bad Meets Evil and
  Wikipedia lists it too.
- **Decisions made by hand** are in [`scope.toml`](../src/stan/corpus/scope.toml), each with
  its reason: 16 songs added, 15 left out and 16 details corrected. The file also lists who
  was in each rap group, the other names people go by, and who is behind the legal names in
  songwriting credits.
- **Left out:** leaks, unreleased songs, bootlegs, mash-ups, concerts, and remixes that only
  repeat the original's words. The 199 tracks that only MusicBrainz lists are saved in
  `left_out.parquet` for a second look.

## Sources

| Source | Used for |
|---|---|
| [MusicBrainz](https://musicbrainz.org) | Track lists, release dates, credits, recording codes and links |
| [Wikipedia](https://en.wikipedia.org) | Confirming songs; guests, producers and writers MusicBrainz lacks; most life events; which songs share a subject |
| [LRCLIB](https://lrclib.net) | Lyrics and timing |
| [CMU Pronouncing Dictionary][cmu], from Carnegie Mellon University | How words sound |
| [ListenBrainz](https://listenbrainz.org) | How often each song is played, on 2026-12-30. It is saved in [`plays.csv`](../src/stan/crowd/plays.csv), because the site asks for a free key now |
| [AcousticBrainz](https://acousticbrainz.org) | The tempo of 380 songs. It is saved in [`tempos.csv`](../src/stan/speed/tempos.csv), because the project has ended |
| [Lyrics-MIDI-Dataset][others], through the old StanLyric corpus | Songs by others in `data/raw/other_songs.parquet`, to tell what anyone might say. They never leave this computer |

Every response is saved in `data/raw`, so a rebuild takes about half a minute. A full refresh
takes about half an hour because MusicBrainz allows one request per second.

## Tables

All in `data/processed`, joined by `song_id`.

| Table | One row per | Columns |
|---|---|---|
| `songs` | Song or skit | Title, artist, guests, performers, tier, album, disc, track, release date, year, length, skit flag, MusicBrainz ID, vocalists, producers, writers, samples, recording codes, links |
| `lyrics` | Song or skit with lyrics | Word count, whether it has line and word timing, LRCLIB ID, how many versions LRCLIB has and how many share this text |
| `lines` | Line of lyrics | Line number, stanza, heading above it, who performs it if a heading says so, start, end, whether it repeats an earlier line, text |
| `words` | Word | Line and word number, start for songs with word timing, text, usual spelling, sounds, syllables, whether the sounds are a guess, whether it is an ad-lib |
| `events` | Event in his life | Date, kind, what happened, source |
| `sections` | Verse, hook or other section, once the models have run | Type, performers, first and last line, start, end, whether the model was sure, and who made the split |
| `passages` | Passage of about eight lines, once the models have run. Passage 0 is the whole song | Its lines and their text, whether it is his, what it is about and which model says so, theme, people, mood, story, and its topic by each method |
| `topics` | Topic of each method | Name, telling words, number of passages and songs |
| `pairs` | Two songs about the same thing in different words | How close they are, what they share, whether that is a stretch, what a fan said |
| `quotes` | Link from a newer song to an older song or album | What links them (a quote, a title or an album), the lines, how much the passage is worth in bits, the shared words, its share of the shorter song, whether they are versions of one song, a number for the phrase, whether he performs all of it |
| `speed` | Song with timed lines, and one more for each person who raps in it alone | Words, seconds, syllables per second, the fastest 15 and 30 seconds and when they start, tempo, syllables per beat |
| `crowd` | Song with at least 100 plays | Plays, listeners and plays per listener, whether it was a single, US chart peak and sales award, place on the album, and how far it beats what is usual for that place |
| `left_out` | Track only MusicBrainz lists | Title, performers, release, date |

- `tier` is 1 for studio albums, 2 for other songs he leads (including D12 and Bad Meets
  Evil), and 3 for songs led by someone else.
- `release_date` is the first official release. It is shorter than a full date when the day
  or month is unknown.
- `artist` is whoever the song is credited to first, so Eminem is under `guests` in tier 3.
- `performers` is everyone credited on the song, with rap groups split into their members. Not
  all of them have to appear on it.
- `writers` includes the writers of songs that are sampled, such as Billy Squier on *Shady XV*.
- `isrcs` are recording codes. Each one points to the exact recording on streaming services.
  `links` go straight to it there.
- A line ends when the next one starts or the vocals pause. Lines without timing have no start
  or end.
- `named` lists who performs a line, if a heading in some version of the lyrics says so. `heading`
  is only what the chosen version has.
- `repeated` marks a line that says the same as an earlier one in its song: 16.5% of lines.
- `ad_lib` marks the words printed in brackets: 3.3% of words.

## How words are described

Transcribers write the same word in many ways, and spelling says little about rhyme. So
[`words.py`](../src/stan/corpus/words.py) adds two things to every word:

- **Its usual spelling**, which is what we count it under. "'Cause" and "cuz" are both "because",
  "runnin'" is "running", and 1999 is "nineteen ninety nine".
- **Its sounds**, in the alphabet of the CMU dictionary: one symbol for each sound, with a digit
  on every vowel for its stress. "Stan" is "S T AE1 N".

Slang and names that the dictionary lacks are in [`slang.toml`](../src/stan/corpus/slang.toml):
359 words with their sounds, and 228 other spellings. Many more follow from a known word, as
"ridaz" does from "ride". Initials are read letter by letter. What is left, one word in 200, gets
a guess from smaller pieces, and `guessed` says so.

## How a version is chosen

A search on LRCLIB returns up to 20 versions of a song, and most songs reach that limit. The
code in [`lyrics.py`](../src/stan/corpus/lyrics.py) picks one:

1. Keep texts that at least one version of the official length (within 3 seconds) uses.
2. Drop fragments and other songs filed under the wrong title.
3. Drop censored texts. For *Love the Way You Lie*, 19 of 20 versions are censored.
4. Prefer a version whose timing covers the whole text and fits its length.
5. Then prefer the longest text that at least two versions share.

That text is the only source of the words. [`lines.py`](../src/stan/corpus/lines.py) numbers its
lines and matches the times onto them, because some of the timing files are censored or out of
order. Stanza breaks and headings that name the performers can come from any other version of the
song, even a censored one.

## How the songs are described

[`passages.py`](../src/stan/meaning/passages.py) cuts the 429 songs with lyrics into 4,320 passages,
short enough to be about one thing. 78% have 6 to 10 lines, and 78% end where a stanza does. Lines
that repeat an earlier one are left out, so a hook counts once.

Gemma and Qwen read each song and its performers, but not its title, album or date. For every
passage they fill in a form:

- **About:** one plain sentence that doesn't quote the lyrics.
- **Theme:** its main subject in one to three words.
- **People:** the real people it is about or speaks to.
- **Mood:** angry, cocky, joking, menacing, sad, sorry, loving, determined or thoughtful.
- **Story:** his life, made up, or neither.

The table has what Gemma says. Where Gemma has no answer, or repeats more than five words in a row
from the song, it has what Qwen says. If that repeats the lyrics too, the passage has no
description.

`his` marks the passages where he performs more than half of the lines. Until there is a table of
sections, only the 128 songs without guests count: 1,275 passages.

In `pairs`, `meaning` and `words` are places in a list: 1 if each song is the other's closest.

**Vectors** of the passages, the sentences and 2,590 test searches are in `data/answers`, one file
for each model: 4,096 numbers per text from Qwen3-Embedding 8B, and 384 from GIST-small.

**To check the vectors,** [`subjects.toml`](../src/stan/meaning/subjects.toml) lists 58 songs under
24 subjects, from Wikipedia's categories. [`searches.toml`](../src/stan/ir/searches.toml) has 48
searches by what a song is about, with the songs that count as right.

## Labels made by hand

These are in `labels/`, and Git keeps them.

| File | One row per | Columns |
|---|---|---|
| `sections.csv` | Section of a song that was split by hand | Song, version of its text, first line, type, performers |
| `passages.csv` | Description that was checked | Song, first and last line, theme in the fan's own words, model, sentence, which parts are wrong |
| `pairs.csv` | Pair of songs in the quiz | The two songs, whether they are alike |
| `quotes.csv` | Link that was checked | Newer song, older song or album, kind, answer: `known`, `new` or `no` |
| `game.csv` | Round of a game | Its ID, whether it was right |

## Checks

| Check | Result |
|---|---|
| Text against the old StanLyric corpus | 63 songs compared; a median 95% of words match in both directions |
| Speed against six published counts for *Rap God*, *Majesty* and *Godzilla* | Within 4%, from line timing |
| Tempo from the lyrics against AcousticBrainz | The same in 273 of 344 songs, or double or half. Luck would give 9% |
| Plays against the US charts | 14 of 16 top-10 hits on his albums are in the most played third of their album |
| Plays against US sales awards | Inside each album, a rank correlation of 0.58 |
| Quotes against callbacks that people have written about | 9 of 14 found |
| Sounds of words | 99.5% come from the dictionary, the slang list, or a known word with an ending |
| Syllables against [an expert's transcription][mcflow] of seven songs | The same number in 99.4% of 3,631 words |
| Release years against Wikipedia's singles page | 274 of 302 match; the other 28 are one year apart, mostly because it lists the single's year |
| Wikipedia's track lists | Every title is in the table or accounted for |
| Song list against the iTunes store | None of the official songs among 237 matching tracks was missing |
| Chosen text against the other full wordings online | 51 songs have three or more. A more typical one would raise agreement by over one point in 8 of them, and by over three points in none |
| Songs that share more than 15% of their five-word runs | Four pairs, all genuine reworkings (see below) |

## Known problems

- **13 songs have no lyrics** on LRCLIB: *Any Man*, *Front Page*, *Freestyle* (DJ Kay Slay),
  *Fuck Off*, *Get Back*, *Green and Gold*, *I Remember*, *I'm Gone*, *Microphone Autopsy*,
  *My Ballz*, *No More to Say*, *Pistol Poppin'* and *What the Beat*.
- **30 songs have no usable timing**, including all 10 on *The Underground EP*. Four are
  album songs: *313*, *No One's Iller*, *One Shot 2 Shot* and *When the Music Stops*.
- **Three skits have no words:** *Curtains Up* on *The Eminem Show*, *Final Thought* on *Encore*
  and *Bizarre* on *D12 World*. The first one [has none to transcribe][curtains].
- ***The Anthem* is a fragment** of 172 words.
- **Two songs exist only in censored form:** *Bad Influence* (29 words with asterisks) and
  *The Warning* (10). Their usual spelling has the words in full.
- **Some words repeat across songs.** *'97 Bonnie & Clyde* reworks *Just the Two of Us*,
  *Bad Influence* reuses the *Hazardous Youth* verse, the *Shake That* remix shares its hook,
  and *Hustlers & Hardcore* shares lines with *Hellbound*.
- **Hardly any verse labels.** For 27 songs, some version says who performs which lines. Working
  out the rest is phase 2.
- **34 songs have no stanza breaks** in any version.
- **Credits are uneven.** Producers are known for 82% of songs and writers for 81%. The studio
  albums are nearly complete, except for the producers of *Infinite*. *The Underground EP* has
  neither, and half the guest verses lack writers. Singers (44%) and samples (12%) are patchy
  everywhere.
- **Few direct links.** 88% of songs have a recording code, but only 23% have a link.
- **17 release dates lack a day**, and two songs that were never on an official album have no
  album name.
- **Lyrics are transcribed by volunteers.** Expect small mishearings. 245 songs have only one full
  wording online, so nothing can confirm it.
- **Event dates are only as exact as their source,** so some are just a month or a year.
- **Some plays are missing.** *Forever* gets about a sixth too few, because it is filed under Drake,
  and *The Conspiracy Freestyle* gets none. Outside the studio albums, 23 songs miss more than a
  tenth of theirs. People who use ListenBrainz aren't the general public either: *Without Me*, his
  most streamed song on Spotify, is only thirteenth there.
- **Tempos are known for 311 of the 399 timed songs.** For the rest, the two sources disagree or
  neither is sure.

## Files for the portfolio

These have no lyrics, so they can be public.

| File | What is in it | Size |
|---|---|---|
| `stan_web_index.json` | Which words are in which block of about eight lines, for the search | About 6 MB |
| `stan_ir_insights.json` | The facts on the cards | About 7 KB |
| `stan_web_meaning.json` | A sentence for every passage and song, their vectors, and five similar songs for each song | About 3 MB |
| `map.html` | The map, complete in one file | About 85 KB |
| `quotes.html`, `speed.html`, `crowd.html` | A picture each, complete in one file | Up to 105 KB |
| `game.html` | Odd one out, and which song is this? | About 20 KB |

**To search by meaning,** the page has to do what [`search.py`](../src/stan/ir/search.py) does. It
doesn't do this yet, and the model hasn't been tried in a browser.

1. Load `model` with [Transformers.js][tjs], in its 34 MB version: `dtype: "q8"`. Turn the search
   into a vector with `{ pooling: "cls", normalize: true }`.
2. Read `vectors` from base64 into an `Int8Array`. Each of the `sentences` has 384 numbers. Multiply
   them with those of the search and add them up. The more, the closer.
3. Give every song the score of its closest sentence. `songs` has the number of each sentence's song
   in the index, and `lines` its first and last line.
4. Bring this score and the one for words to an average of 0 and a standard deviation of 1, among
   the songs with sentences. Then add the two. Skits have no sentences, so only their words count.
5. Show the closest sentence as the reason. `similar` has the numbers of the five closest songs.

**The map** fits in an `<iframe>`. It is light or dark like the reader's computer, unless its
`<html>` says `data-theme="light"` or `"dark"`. Every choice can go in its address, as in
`map.html#view=pca&areas=no`:

| | Choices | At first |
|---|---|---|
| `song` | A title | `Stan` |
| `view` | `umap` or `pca` | `umap` |
| `areas` | Names of areas: `yes` or `no` | `yes` |
| `words` | Closest songs by shared words: `yes` or `no` | `yes` |
| `about` | What the song is about: `yes` or `no` | `no` |
| `light` | What to light up, such as `Mood: Sad` | Nothing |

**The other pictures** work the same way. The address of `quotes.html` can name a `song`, and that
of `speed.html` and `crowd.html` a `song` and a `view`, as in `crowd.html#view=On+repeat&song=Stan`.

## Use

Lyrics are copyrighted. They stay on this computer, Git ignores them, and nothing published from
this project includes them beyond short quotes. The same goes for vectors of the lyrics, because
[they can be turned back into text][inversion]. The site and notebooks use derived numbers and our
own sentences.

The lyrics can't be read back from the search index: it places words in blocks of about eight
lines, and shows at most three words in a row.

To add a new album, put its MusicBrainz release in `scope.toml` and run
`python -m stan.corpus --refresh`.

[cmu]: https://github.com/cmusphinx/cmudict
[mcflow]: https://github.com/Computational-Cognitive-Musicology-Lab/MCFlow
[curtains]: https://eminem.fandom.com/wiki/Curtains_Up_(Skit)
[others]: https://huggingface.co/datasets/asigalov61/Lyrics-MIDI-Dataset
[tjs]: https://huggingface.co/docs/transformers.js
[inversion]: https://arxiv.org/abs/2310.06816
