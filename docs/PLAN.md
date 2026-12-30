# Stan: project plan

Version 9, 2026-12-30. The code for phases 0 to 5 is done, and so is a lyric search for the
portfolio. One Colab run answers the questions of phases 2 and 4 together. The details of phase 5
are in [PHASE5.md](PHASE5.md). The voice is shelved, because it costs money. Its plan is in
[VOICE.md](VOICE.md).

Stan is a data-driven story of Eminem's lyrics from 1996 to 2026. It is built on a new
Eminem-only dataset and tracks what he raps about, how he raps it, and who he raps with over
time. Every method is scored against fan beliefs that we write down before seeing any results.
It ends as a scrollytelling website with Spotify-Wrapped-style cards.

It is a fan project first. The checks only need to be good enough to keep the story honest.

## 1. The question

**Who is the real Slim Shady?**

Eminem has three names for himself, and he named an album after each one: *The Slim Shady LP*,
*The Marshall Mathers LP* and *The Eminem Show*. Fans say they can tell who is talking. Can a
machine? Every chapter is one kind of evidence:

| Clue | Question | Methods | Main picture |
|---|---|---|---|
| What he says | What does each self talk about, and when does each one show up? | Topic models, LLM labels, clustering | A river of themes from 1996 to 2026, with life events |
| Who he talks about | Who is on his mind: Kim, Hailie, his mother, Proof, Dre? | Name finding, networks | A timeline with one lane per person |
| How he builds a verse | Does Slim rhyme differently from Marshall? | Rhyme by sound, speed, vocabulary, flow | A verse you can see and play |
| How he sounds ([shelved](VOICE.md)) | Can you hear who is talking? | Speech processing: timing, pitch, vowels, voice ID | A voice map, where every verse is a dot placed by its sound |
| The verdict | Do the clues agree? | A classifier, a model that dates verses, the fan scorecard | A police line-up of his three selves |

The ending is *The Death of Slim Shady* (2024). We give its Slim verses to a model that guesses
when a verse was made. Is this the old Slim, or a 51-year-old doing an impression of him?

The story works whichever way the data falls. If the three separate cleanly, we show how fans
can tell. If they don't, Slim was one man in a costume all along.

### What fans believe

A second question runs through every chapter: can a machine rediscover what fans believe, and
catch where they are wrong? The [30 beliefs](fan_priors.md) are written down before any trend is
measured, each with its own test. Every method gets a scorecard: confirmed, contradicted or not
detected. Any surprise gets a close reading. Writing the list first is what makes "the machine
rediscovered it" an honest claim.

### What earlier studies found

Some of the "known facts" are contested:

- **Werner (2022)** is the closest academic study: 211 album songs, about 148K words. Profanity
  fell across the three eras critics describe, from 19 to 16.5 to 14 per 1,000 words. The study
  did not find the expected peak in family themes in 2009–2013, or a rise in political language
  in 2017–2020. We can revisit both with newer methods, and add *The Death of Slim Shady* and his
  guest verses.
- **DopeLearning (2015)** ranked Eminem 39th of 94 rappers on rhyme density. The authors noted
  that rappers like him, who bend pronunciation to make words rhyme, rank lower than expected. A
  measure that handles this would be a real contribution.
- **Vocabulary verdicts depend on the method.** The Pudding's count puts him mid-pack (4,494
  unique words in his first 35,000). A Musixmatch study put him first (8,818 unique words across
  his 100 longest tracks).

## 2. Data

The [data card](data_card.md) describes every table, how it was checked, and its known problems.

### Scope

Tiers 1–3 came to 442 songs and 52 skits.

| Tier | What | Scope |
|---|---|---|
| 1. Albums | 12 studio albums (*Infinite*, 1996, to *The Death of Slim Shady*, 2024), bonus and deluxe tracks, *Slim Shady EP*. Skits are flagged | In |
| 2. Other official releases | Soundtracks (*8 Mile*, *Southpaw*, *Stans*), new songs on *Curtain Call*, *The Re-Up*, *Shady XV* and *Curtain Call 2*, plus D12 and Bad Meets Evil | In |
| 3. Guest verses | His verses on other artists' songs, through 2026 | In |
| 4. Unofficial | Leaks (including songs stolen from his studio and leaked in 2025), unreleased tracks, bootleg mixtapes | Out |

No new solo album had been announced as of mid-December 2026. The pipeline should re-run cleanly
when one arrives.

### Sources

| Source | What it gives us | Access | Status |
|---|---|---|---|
| LRCLIB | Lyrics with a timestamp on each line, and on each word for some songs | Open API, no key | In use |
| MusicBrainz | Track lists, first-release dates, credits, recording codes, links to official players | Open API, 1 request per second | In use |
| Wikipedia | Confirms which songs count; guests, producers and writers MusicBrainz lacks; most life events; the subject of 58 songs; singles, chart peaks and US sales awards | Open API | In use |
| CMU Pronouncing Dictionary | How words sound | Open data | In use |
| Labeling by hand | Who raps which verse, what 100 verses are about, fan beliefs | A few hours | Pages ready, labels next |
| ListenBrainz | Play counts | Public domain. It asks for a free key now, so the counts of 2026-12-30 are saved | In use |
| AcousticBrainz | Tempo of 380 songs | Public domain. It closed in 2022, so the numbers are saved | In use |
| Genius official API | Samples, page views, fan and artist annotations | Free token | Phase 8, needs the token |

Not used:

- **Genius song pages.** The official API doesn't return lyrics, and scraping the pages may
  violate Genius's terms. Lyrics come from LRCLIB instead.
- **Spotify's API.** New apps lost audio features in November 2024. The February 2026 changelog
  removed `popularity`, and developer mode now requires Premium. Later changelogs were not
  checked.

### Design choices

- **The basic unit is a section** (a verse or hook) **plus who performs it.** Results roll up to
  song, album, year and era. This keeps guest verses and sung hooks out of "Eminem's themes" and
  makes solo-versus-guest comparisons possible.
- **Who raps what:** an LLM proposes sections and performers from the lyrics and credits. Pauses
  in the timing don't line up with new stanzas, so the models don't see it. Songs labeled by hand,
  and the 27 songs where some version of the lyrics names the performers, show how often the
  models are wrong at each level of doubt. The labeling page then lists only the songs needed to
  get 98% of lines right.
- **One version per song:** the explicit album version, dated by first official release. We
  compare LRCLIB's versions, keep the text they agree on, and reject any whose timestamps don't
  fit the song's length. That text is the only source of the words. Times are matched onto it,
  because some of the timing files are censored.
- **Hand work survives small fixes.** When a lyric is corrected, labels and answers move to the
  new text if at least 95% of the words still match.
- **Lyrics stay local.** They are ignored by Git, with a pre-commit check as a backstop. The one
  exception is a private Colab session, where the models read them. Those notebooks are committed
  without outputs. The site shows only derived numbers, our own sentences and short quotes. Vectors
  of the lyrics stay private too, because [they can be turned back into text][inversion].
- **The lyric search** finds a song from a few remembered words. It scores words, and pairs of
  neighboring words, with BM25. The portfolio page runs it in the browser from one file. The lyrics
  can't be read back from that file: it places words in blocks of about eight lines, and shows at
  most three words in a row. Phase 4 adds finding songs by what they are about.
- **Storage:** DuckDB and Parquet, with raw API responses cached.

### Limits to keep in mind

- **Speed from line timing is within 4% of published records,** over or under. That is good enough
  to compare songs, but not to claim a record. *Godzilla* comes out at 7.2 words per second over its
  fastest 30 seconds, against the 7.5 that Guinness published, and *Rap God* at 6.5 over 15 seconds,
  against 6.46.
- **Word timing covers 164 songs, and it is too rough for rhythm:** 10.6% of the gaps between
  words are under 60 milliseconds, which nobody can rap. Over a whole song the errors even out, so
  it does help to find the tempo.
- **245 of the 429 songs with lyrics have only one full wording online,** so nothing can confirm
  it. Where there is a second one, about 5% of the words really differ. Only audio can settle
  that.

## 3. What early tests showed

These were quick tests outside the repo. None of them measures a trend over time.

**Finding rhymes by sound works without audio.** [MCFlow][mcflow] is a set of 124 rap songs
transcribed by an expert, including seven of his. We taught a small rhyme finder on the 117 songs
by other rappers and tested it on those seven:

| | Dictionary sounds only | How he really says it |
|---|---|---|
| Rhymed syllables it finds | 75% | 80% |
| Matched to the right rhyme family | 89% | 90% |
| Flagged syllables the expert also marked | 69% | 71% |

It still flags too much, so it is a start and not a finished tool.

**He bends words, and you can measure it.** By the dictionary, the vowels match in 88% of his
rhymes. Going by how he says them, it is 95%. The same expert wrote down both the sounds and the
rhymes, so treat that as a hint.

**He gets named in most songs.** 265 of 429 songs use at least one of his names: Slim or Shady in
190, Marshall or Mathers in 88, Eminem or Em in 91. That gives the persona question evidence to
stand on.

**You can see and hear flow without the recording.** We drew three verses from the transcriptions
and played their rhythm back as notes. *The Way I Am* repeats short, short, long on every beat.
The last eight bars of the first verse of *Lose Yourself* land the same two rhymes on the same
beats. *The Real Slim Shady*, from the same album as *The Way I Am*, has no such pattern. Three
songs prove nothing, but this is the kind of difference we are after.

**The best comparison is the guests on his own songs:** same beat, same year, same track. The old
StanLyric corpus is no help here. Looking for about 70 well-known rap names turned up only some
330 songs among its 36,545.

## 4. Phases

Sizes are guesses, in working sessions.

| | Phase | Done when | Size | Status |
|---|---|---|---|---|
| 0 | **Reset** | Repo archived, renamed and set up | 1 | Done 2026-12-24, except for the new name on GitHub |
| 1 | **Collect** | At least 95% of album songs have lyrics and timing | 2–3 | Done 2026-12-24: 100% have lyrics, 98.2% have timing |
| 2 | **Structure** | Every song is split into sections, and 98% of lines name the right performers | 2 | Code done. Next: the three steps below |
| 3 | **Solid ground** | Every word has its sounds, skits and song facts are in, and hand work survives small fixes | 1–2 | Done 2026-12-27 |
| 4 | **What the songs are about** | Every verse has a plain sentence, we know which way of finding topics works best, and the map, the pairs and the search by meaning are ready | 2–3 | Code done 2026-12-29. Next: the steps below |
| 5 | **[Quotes, speed, the crowd and a game](PHASE5.md)** | Each of the four has passed its checks and has its picture | 5–6 | Code done 2026-12-30. Next: [what is left](PHASE5.md#what-is-left) |
| 6 | **His themes over time** | The river of themes, the cast and the songs that changed him are drawn; first scorecard | 2–3 | Needs phases 2 and 4 and the locked beliefs |
| 7 | **How he builds a verse** | Rhyme, vocabulary and swearing are measured, and checked against earlier studies | 2 | Needs phase 2 and the locked beliefs |
| 8 | **Personas and collaborations** | Slim, Marshall or Eminem for every verse, and who he makes music with | 2 | Needs phase 6 |
| 9 | **The verdict** | The clues are put together, and the scorecard is complete | 1–2 | |
| 10 | **The site** | Live in the portfolio | 3–5 | |

- **From phase 4 on, every phase ends with a rough version of its main picture.** That way we
  judge the storytelling as we go.
- **We plan one phase, build it, then plan the next.** [IDEAS.md](IDEAS.md) has more to pick from.

### Phase 2: what is left

1. Label the 28 trial songs by hand, about 100 verses.
2. Run the Colab notebook, together with phase 4. It asks Gemma and then Qwen about all 429 songs.
3. Check the songs that the labeling page lists. In simulations that took between 69 and 217 of
   the 277 songs that would be left, depending on how good the models are.

### Phase 4: what the songs are about

These are ideas 1 to 5 from [IDEAS.md](IDEAS.md). The code is done, and tested with made-up answers.
The Colab run brings the real ones.

| Idea | How it works |
|---|---|
| **A plain sentence for every verse** | The songs are cut into 4,320 passages of about eight lines. For each one, Gemma and Qwen write a sentence, and give its theme, its mood, the people in it, and whether the story is true or made up |
| **Topic modeling, four ways** | NMF on the words, UMAP and HDBSCAN on the lyrics, and the same on the sentences. The fourth way, a list of themes, waits for the locked beliefs |
| **The map of his songs** | One page with a dot for each of 255 songs, drawn with UMAP or PCA. It starts out as simple as the first sketch. Everything else is an option, such as lighting up a theme, a mood or a person |
| **Same song, different words** | Pairs that are close by meaning but not by shared words. The models say what they share, and a quiz with random pairs mixed in shows whether a fan agrees |
| **Search by meaning too** | The lyric search also compares what you type with our sentences. It takes a model of 34 MB that runs in the browser, so the portfolio needs no server |

**What is left**

1. Run the Colab notebook, then `build` and `score`. The [README](../README.md) has the commands.
2. **Checkpoint:** if the new vectors don't beat the marks below, we stop and rethink.
3. Go over 100 verses by hand with `label`. That shows how often each model is right, and which
   topics are closest to how a fan sorts the verses.
4. Draw the `map`, take the `quiz`, and only then look at the `pairs`. To say what they share, the
   models need a second, short Colab run.
5. Once the beliefs are locked, draft the list of themes, edit it, and add the fourth way.
6. Bring the map, the similar songs and the search by meaning to the portfolio.

**The marks to beat**

| Test | Shared words | An old model, BERT |
|---|---|---|
| Are songs with the same subject on Wikipedia closer than others? 0.5 is luck | 0.55 | 0.63 |
| A right song among the first five, in [48 searches](../src/stan/ir/searches.toml) by what a song is about | 17 | 22, on top of the words |

**Why it works this way**

- **Describe first, then compare.** Slang, jokes and images hide what a verse is about. In quick
  tests, topics made straight from the lyrics came out half mush.
- **The models see the performers, but no title, album or year,** so they have to go by the words.
- **A sentence that repeats more than five words in a row from the lyrics is thrown out,** and the
  other model's takes its place. So our sentences can be published.
- **We cluster five numbers per verse, never the flat picture,** and take the most typical of five
  runs. HDBSCAN is set to look for small groups, as [its guide][leaf] suggests. With its usual
  setting, 11 of 15 runs on stand-in sentences put 83% of the verses into one giant group.
- **Nothing here looks at change over time.** Neither the topics nor the map mention an album or a
  year, because the beliefs aren't locked yet.
- **Searching adds up two scores,** one for words and one for meaning. With BERT, that found more
  songs by subject and still put remembered lines first. Merging the two rankings, the usual way,
  ruined the remembered lines:

| Right song first / in the first five | By what it is about | By three to five of its words |
|---|---|---|
| Words | 21% / 35% | 83% / 93% |
| BERT | 12% / 25% | 3% / 7% |
| Both, scores added up | 25% / 46% | 79% / 90% |
| Both, rankings merged | 27% / 48% | 17% / 39% |

### Phase 5: quotes, speed, the crowd and a game

These are ideas 11, 12, 7 and 6 from [IDEAS.md](IDEAS.md). The code is done, and rehearsed with
invented answers. [PHASE5.md](PHASE5.md) says how each part works, what the checks show, and what is
left.

| Part | How it works |
|---|---|
| **He quotes himself** | Every two songs are lined up the way biologists line up genes. That finds 9 of 14 callbacks that fans have written about. Up to one quote in five is luck, so a fan checks them |
| **Speed and beat** | The fastest 15 and 30 seconds of every song, and how many syllables he fits into a beat. The tempo comes from AcousticBrainz, or from the times of the lines alone |
| **What the crowd picked** | Plays from ListenBrainz, compared inside each album. Which songs would the crowd have made singles, and what makes one last? |
| **Odd one out** | A game with four of our sentences, one from another topic. It tests the topics, and later it is a mini-game on the site |

They describe single songs, so most of it works before the models have answered. Results for the
first two stay hidden until the beliefs are locked, because they give away beliefs 15 and 18.

### Phase 6: his themes over time

These are ideas 8, 9 and 10. All three use one table: how much of each song goes to each theme, in
order of release. It gets its own detailed plan once the answers are in.

- **A list of themes:** if it isn't there yet, the models draft 20–30 themes from what they said
  about each verse, and we edit them by hand. Then both models label every verse, giving the line
  that supports each label. The verses labeled by hand show how accurate that is.
- **The river of themes:** a curve for each theme, with confidence intervals, set against the events
  in his life.
- **Turning points** detected automatically, so the data proposes its own eras to compare with
  the critics' eras.
- **The cast:** a timeline of everyone he raps about, such as Kim, Hailie, Debbie, Proof, Dre, MGK,
  Mariah Carey and Benzino.
- **Songs that changed him:** which songs were new against everything before them, and stuck.
- *Main pictures:* the river of themes and the cast.

### Phase 7: how he builds a verse

- **Rhyme:** first reproduce DopeLearning's measure, then build one that works by sound and
  catches near-rhymes and multi-syllable rhymes.
- **Vocabulary:** a count comparable to The Pudding's, plus new words per album.
- **Swearing:** Werner's figures, using the study's own word list.
- **Smaller signals:** "I" against "you", how often he names himself, and how much of each song is
  hook.
- *Main picture:* a verse you can see and play.

### Phase 8: personas and collaborations

- **Personas:** Slim, Marshall or Eminem for every verse, with the line that gives it away.
- **Collaborations:** networks of guests, producers, writers and hook singers over time. Guests on
  the same track are the control group, both for a "same-track showdown" and to see whether he
  raps differently as a guest.
- **Album fingerprints** that group albums by theme and style.
- **"What changed?" in plain English.** Following Zhong et al. (2024), an LLM proposes
  differences between eras in words, and each one is tested statistically.
- **What fans look up:** page views and annotations from Genius, next to the plays of phase 5.
- **Summaries:** on Colab, the main model writes a short summary of every song, album and era.
  These help us make sense of it all and give the site raw material.

### Phase 9: the verdict

Can a model tell the three apart from words alone, from flow alone, and do those agree? Which year
does it give the 2024 Slim verses? Which of his selves do listeners play most? Then the fan
scorecard. *Main picture:* the line-up.

### Phase 10: the site

One chapter per clue, in the GitHub Pages portfolio, where it replaces the StanLyric page. The
music comes from official players, and the story is written by hand. It stays short: at most one
picture and one card for each idea, and about eight sections in all.

- **Stan Wrapped:** a card per album, plus "pick your 5 favorite songs" for a shareable personal
  card (persona mix, era, top theme, speed and rhyme percentiles).
- **An option:** tell it as letters from an obsessive fan who went through everything. That is
  where the name Stan earns its place.
- **Stack:** SvelteKit with D3 and Scrollama, fed by small lyric-free data files exported from
  Python. The alternatives are Observable Framework, which feels more like a dashboard, and
  Quarto, which is closest to notebooks.
- **Other outputs:** the analysis notebooks, a blog-style write-up, and possibly a workshop paper
  on using fan beliefs written in advance to evaluate topic models over time. Venues to check:
  NLP4MusA (last held March 2026), ISMIR late-breaking demos, and Computational Humanities
  Research.

## 5. Models: open, on Google Colab

No paid AI services. The computer is an Apple M1 with 8 GB of RAM, so only small models run there.
Open-weight models do all the LLM work as batch jobs on a Colab A100, and we save their answers as
tables. One session can answer several jobs.

| Model | Job | Download |
|---|---|---|
| [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it-qat-w4a16-ct), Google | Main reader: sections, descriptions, pairs | 23 GB |
| [Qwen3.8 27B](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4), Alibaba | Second opinion on the same songs | 20 GB |
| [Qwen3-Embedding 8B](https://huggingface.co/Qwen/Qwen3-Embedding-8B), Alibaba | Vectors of the lyrics and of our sentences | 15 GB |
| [GIST-small](https://huggingface.co/avsolatorio/GIST-small-Embedding-v0) | Vectors for the search page, where the big one doesn't fit | 0.1 GB |

The first two are compressed versions. The licenses are free: MIT for GIST-small, and Apache 2.0 for
the rest. [`run_models.ipynb`](../notebooks/run_models.ipynb) runs one after the other.

- **Why Gemma leads:** it had the best score of any open model in LALA (October 2026), where
  experts graded answers about literature and language. It beat DeepSeek R1, which is more than 20
  times its size. Qwen3.8 wasn't in that test.
- **Why Qwen3.8 is second, not Qwen4:** Qwen4 is too big for an A100.
- **Pop culture:** Gemma beats Qwen3.8 on this on the UGI leaderboard, so Gemma's word counts
  first.
- **Refusals are the main risk.** The same leaderboard rates willingness on touchy prompts out of
  10. Gemma gets 1 to 2.5, and Qwen3.8 gets 3 to 4. Our form has no room for a refusal, so one
  would look like a careless answer.
- **That is what the 28 trial songs are for.** They are about 100 verses, some of them the most
  violent he has. The labels made by hand show how careful each model was. If neither was, we try
  a Mistral model that fits.
- **Why Qwen3-Embedding 8B makes the vectors:** it has the best score of the open models that
  [we compared](IDEAS.md#models). Of those small enough for a web page, GIST-small was best at
  grouping texts and at judging how alike they are.
- **Size limit:** a model has to fit in the 40 GB of an A100.
- **Batch jobs only:** Colab's rules don't allow hosting web services, so the models run inside
  the notebook.

## 6. Checks

- [x] Speed against published records: within 4%
- [x] Syllables against an expert's transcription of seven songs: the same in 99.4% of words
- [x] Lyric search: three to five words of a song bring it up first 83% of the time, and longer
  pieces 99% of the time
- [ ] Who raps what: 98% of lines right, judging by the songs labeled by hand
- [ ] Rhymes against the same transcription, and rhyme density against DopeLearning
- [ ] Vocabulary against The Pudding
- [ ] Profanity against Werner
- [ ] Descriptions: right in nine of ten verses checked by hand
- [ ] Vectors: better than shared words and BERT at finding songs with the same subject
- [ ] Topics: the same across reruns, and like the themes that a fan gives the verses
- [ ] Pairs: ring true more often than random ones
- [ ] Search by meaning: finds more than words alone, and remembered lines still come first
- [ ] Quotes: nine of 14 known callbacks found, and half of the strongest links ring true
- [x] Tempo: from the lyrics alone, the same as AcousticBrainz in 79% of songs
- [x] Plays: agree with chart peaks and US sales awards inside each album
- [ ] Odd one out: a fan finds it in at least two rounds of three
- [ ] Confidence intervals on every trend

## 7. Left out on purpose

- Voice cloning, or any audio that pretends to be him.
- Ripping from YouTube or streaming services, and leaks.
- Off-the-shelf sentiment scores. They aren't built for rap, where an insult can be a joke.

## 8. Decisions

Settled:

1. **Scope:** tiers 1–3. Leaks and unreleased songs are out.
2. **Who raps what:** an LLM proposes it, and the doubtful songs are checked by hand.
3. **LLM:** open-weight models on Google Colab, and no paid AI services.
4. **Audio:** [shelved](VOICE.md) on 2026-12-29. Nothing in this project may cost money.
5. **Website stack:** SvelteKit.
6. **Archive:** everything in `archive/` stays local, with an ignore rule.
7. **Portfolio page:** a lyric search for now. The Stan site replaces it in phase 10.
8. **Fan beliefs:** start from a drafted list and edit it before seeing any results.
9. **What comes next:** ideas 1 to 4, then 5, picked on 2026-12-29. Ideas 6 to 12 follow in two
   rounds: 11, 12, 7 and 6 in phase 5, then 8, 9 and 10 in phase 6.
10. **Vectors:** from Qwen3-Embedding 8B, on Colab.
11. **The map stays simple.** Anything extra is an option.
12. **We build the options, but the site shows only the best:** at most one picture and one card for
    each idea.

Still open:

- Is "Who is the real Slim Shady?" still the right thread, now that the voice is shelved?
- Should the two Benzino disses, *Nail in the Coffin* and *The Sauce*, count as official?
- The Genius token is free and can wait until phase 8.
- Belief 18 counts quotes per song. Should it count them per 100 older songs instead? A late song
  has far more to quote.

## 9. The repo

The old project is the commit before Stan's first one, tagged `stanlyric-final` on this computer.
Its files are in `archive/`, which Git ignores. Two of its ideas live on in `stan.meaning`,
rewritten small: checks for topic coherence and stability, and scoring of distinctive words. A
third may follow: Leiden clustering (`src/embedding_communities.py`).

Still to do:

- Rename the GitHub repo to `stan`. GitHub redirects the old links.
- One old notebook in GitHub's history shows part of a song's lyrics in its output.

```text
stan/
|-- src/stan/     # sources, corpus, sections (who raps what), meaning, quotes, speed, crowd,
|                 # and ir (the lyric search)
|-- notebooks/    # 01_corpus_audit, and run_models for Colab
|-- labels/       # labels made by hand: line numbers, names and themes, no lyrics
|-- site/         # SvelteKit app, to come
|-- docs/         # PLAN.md, PHASE5.md, IDEAS.md, VOICE.md, fan_priors.md, data_card.md
|-- tests/
|-- data/         # local only
`-- archive/      # local only: old StanLyric files
```

Tooling: Conda, Python 3.12, ruff, pytest and DuckDB. The PyStan library also imports as `stan`,
which only matters if we ever use it.

## 10. References

- [Werner (2022), stylistic development in Eminem's lyrics](https://fis.uni-bamberg.de/handle/uniba/55336)
- [DopeLearning, Malmi et al. (2015)](https://arxiv.org/abs/1505.04771)
- [MCFlow, a corpus of rap transcriptions][mcflow]
- [Zhong et al. (2024), Explaining Datasets in Words](https://arxiv.org/abs/2409.08466)
- [Comparison of LLM topic models (2025)](https://arxiv.org/abs/2502.14748)
- [Morris et al. (2023), text embeddings reveal almost as much as text][inversion]
- [UMAP's guide to clustering](https://umap-learn.readthedocs.io/en/latest/clustering.html)
- [BERTopic: topics over time](https://maartengr.github.io/BERTopic/getting_started/topicsovertime/topicsovertime.html)
- [The Pudding: vocabulary in hip hop](https://pudding.cool/projects/vocabulary/)
- [Guinness: largest vocabulary](https://www.guinnessworldrecords.com/world-records/405827-largest-vocabulary-for-a-recording-artist)
- [Guinness: Eminem's fastest verses](https://www.guinnessworldrecords.com/news/2023/10/eminem-the-fastest-rapper-of-all-time-can-spit-out-7-5-words-per-second-759386)
- [CMU Pronouncing Dictionary](https://github.com/cmusphinx/cmudict)
- [LRCLIB](https://github.com/tranxuanthang/lrclib)
- [MusicBrainz rate limits](https://musicbrainz.org/doc/MusicBrainz_API/Rate_Limiting)
- [Genius API methods, from the lyricsgenius docs](https://lyricsgenius.readthedocs.io/en/stable/reference/genius.html)
- [Spotify API changes, November 2024](https://developer.spotify.com/blog/2024-11-27-changes-to-the-web-api)
- [Spotify API changelog, February 2026](https://developer.spotify.com/documentation/web-api/references/changes/february-2026)
- [Spotify developer access update, February 2026](https://developer.spotify.com/blog/2026-02-06-update-on-developer-access-and-platform-security)
- [Eminem discography](https://en.wikipedia.org/wiki/Eminem_discography)
- [New-album rumors, December 2026](https://eminemnews.com/50-cent-eminem-new-album-crazy-400-million-2026)
- [The 2025 leak case](https://www.euronews.com/2025/03/20/unreleased-eminem-music-stolen-and-sold-online-former-studio-engineer-charged)
- [NLP4MusA 2026 proceedings](https://aclanthology.org/2026.nlp4musa-1.0.pdf)
- [LALA, a literary and linguistic analysis benchmark (2026)](https://arxiv.org/abs/2610.34080)
- [UGI leaderboard: refusals and pop-culture knowledge](https://huggingface.co/spaces/DontPlanToEnd/UGI-Leaderboard)
- [Google Colab FAQ](https://research.google.com/colaboratory/faq.html)

[mcflow]: https://github.com/Computational-Cognitive-Musicology-Lab/MCFlow
[inversion]: https://arxiv.org/abs/2310.06816
[leaf]: https://hdbscan.readthedocs.io/en/latest/parameter_selection.html#leaf-clustering
