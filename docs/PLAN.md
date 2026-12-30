# Stan: project plan

Version 7, 2026-12-29. The code for phases 0 to 3 is done, and so is a lyric search for the
portfolio. The voice, phases 4 and 7, is shelved because it costs money. What comes next is being
picked in [IDEAS.md](IDEAS.md), and then this plan gets rewritten.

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
| How he sounds | Can you hear who is talking? | Speech processing: timing, pitch, vowels, voice ID | A voice map, where every verse is a dot placed by its sound |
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

Some of the "known facts" are contested, and his voice is open ground:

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
- **We found no acoustic study of his voice.** The methods have worked on others: [Taylor Swift's
  accent over her career][swift], and [2Pac's][tupac].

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
| Wikipedia | Confirms which songs count; guests, producers and writers MusicBrainz lacks; most life events; chart peaks later | Open API | In use |
| CMU Pronouncing Dictionary | How words sound | Open data | In use |
| Labeling by hand | Who raps which verse, fan beliefs, a small test set | A few hours | Page ready, labels next |
| Recordings | How he sounds | Files we own | Phase 4 |
| Genius official API | Samples, page views, fan and artist annotations | Free token | Phase 6, needs the token |
| Last.fm | Listener and play counts, mood tags | Free key | Phase 6, needs the key |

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
  without outputs. The site shows only derived numbers and short quotes.
- **So does the music.** We use our own files, on one computer and in a private Colab. We save
  measurements, never audio, and none of it goes into Git or onto the site.
- **The lyric search** finds a song from a few remembered words. It scores words, and pairs of
  neighboring words, with BM25. The portfolio page runs it in the browser from one file. The lyrics
  can't be read back from that file: it places words in blocks of about eight lines, and shows at
  most three words in a row.
- **Storage:** DuckDB and Parquet, with raw API responses cached.

### Limits to keep in mind

- **Speed from line timing runs about 3% low,** which is good enough for trends but not for
  record claims. *Godzilla* comes out at 7.25 words per second over its fastest 30 seconds, against
  the 7.5 that Guinness published, and *Rap God* at 6.25 over 15 seconds, against 6.46.
- **Word timing covers 164 songs, and it is too rough for rhythm:** 10.6% of the gaps between
  words are under 60 milliseconds, which nobody can rap.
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
| 4 | **Voice pilot** | Five tests on 12 songs show whether his voice can be measured | 1–2 | Shelved 2026-12-29. It needs 17 tracks, $21.93 |
| 5 | **How he builds a verse** | Rhyme, speed, vocabulary and swearing are measured, and checked against earlier studies | 2 | Needs phase 2 and the locked beliefs |
| 6 | **Themes, people and personas** | Three kinds of topic model, his personas and the people in his life; first scorecard | 3–4 | Needs a list of themes and hand-labeled test verses |
| 7 | **His voice across the career** | The voice map, with the parts that passed in phase 4 | 2–3 | Shelved with phase 4 |
| 8 | **The verdict** | The clues are put together, and the scorecard is complete | 1–2 | |
| 9 | **The site** | Live in the portfolio | 3–5 | |

- **Without the voice,** phases 5, 6 and 9 still make a complete story.
- **From phase 5 on, every phase ends with a rough version of its main picture.** That way we
  judge the storytelling as we go.
- **We plan one phase, build it, then plan the next.**

### Phase 2: what is left

1. Label the 28 trial songs by hand, about 100 verses.
2. Run the Colab notebook. It asks Gemma and then Qwen about all 429 songs.
3. Check the songs that the labeling page lists. In simulations that took between 69 and 217 of
   the 277 songs that would be left, depending on how good the models are.

### Phase 4: the voice pilot

**Shelved on 2026-12-29,** because nothing in this project may cost money. The details stay here in
case that changes.

**Goal:** find out on 12 songs whether his voice can be measured well enough to carry a chapter,
and get a first look at Slim next to Eminem.

**Done when** each of the five tests has a verdict, and the first voice map is drawn: every line of
the two *Guilty Conscience* songs is a dot, placed by how it sounds and colored by who is talking.

**The 12 songs**

| Songs | Why these |
|---|---|
| [*The Real Slim Shady*][t1], [*The Way I Am*][t2], [*Rock Bottom*][t3], [*Lose Yourself*][t4], [*Not Afraid*][t5], [*Love the Way You Lie*][t6], [*The Monster*][t7] | An expert [wrote down every verse][mcflow]: 4,792 syllables, each with its place in the bar and how he said it |
| [*Guilty Conscience*][t8] | Slim in 1999. The a cappella is on sale, so we know what his voice really sounded like |
| [*Guilty Conscience 2*][t9] | [Slim and Eminem argue][gc2] in one recording, 25 years later |
| [*3 a.m.*][t10] | The *Relapse* accent |
| [*Rap God*][t11] | The speed test: [157 syllables in 16.45 seconds][rapgod] |
| [*My Band*][t12] | Six voices from D12 |

**Five extras**

| Track | What it's for |
|---|---|
| *Guilty Conscience*, [a cappella][t13] and [instrumental][t14] | His real voice, and the beat it belongs on |
| *Just Don't Give a Fuck*, [a cappella][t15] | Three and a half more minutes of his real voice |
| *Rap God*, [instrumental][t16] | A loud modern beat to hide those voices in |
| [*Rap Game*][t17] | The D12 voices again, on another recording |

**Buying them.** All 17 cost $21.93 in the iTunes Store, which sells songs with [no copy
protection][itunes]. Each link opens the right version: explicit, and about as long as the one our
lyrics belong to. If the Music app hides the store, [turn it on in the settings][store]. Songs
already owned on CD or as files work too. Streaming downloads don't: they are protected, and we
won't break that.

**How it works**

| Step | Where | Tool |
|---|---|---|
| Check the files, copy only the sound, and mix his real voice with beats | Mac | `python -m stan.voice prepare` |
| Lift out the voice | Colab | [audio-separator][sep] with [Kimberley Jensen's model][kim], the best of 81 in its own list |
| Find the beats | Colab | [Beat This!][beat] |
| Take voiceprints | Colab | [ReDimNet2][redim], which has also learned from singing |
| Time every sound | Mac | [Montreal Forced Aligner][mfa], with the word sounds from phase 3 |
| Measure pitch and vowels | Mac | [SwiftF0][f0] and [Praat][praat] |
| Run the tests | Mac | `python -m stan.voice score` |

**The tests**

| Test | Answer key | Pass mark | What it opens |
|---|---|---|---|
| Is the voice clean? | His real voice, which we hid in beats ourselves | Pitch within half a semitone in 90% of lines, and average vowels within 5% | The voice chapter. If this fails, there is none |
| Is the timing right? | The transcriptions | 85% of syllables on the right sixteenth note | His flow, speed and breathing |
| Can we hear him bend a word? | 44 vowels that the expert heard differently from the dictionary | In 70% of them, our vowel is closer to what he said | Accents, and rhymes that only work the way he says them |
| Do we know who is rapping? | Five songs labeled by hand | 95% of lines, with the D12 voices learned on one song and tested on the other | Voice ID as a double check on who raps what |
| Does Slim sound different? | *Guilty Conscience 2*, labeled by hand | None. It is a first look | A first answer to how the story ends |

Each test opens its own part of phase 7, so one failure doesn't sink the rest. Only the first is a
must. It also shows how well his mid-range and his pauses survive, which beliefs 29 and 30 need.
*Rap God* may add a bonus: if the record and its instrumental line up exactly, taking one from the
other leaves his real voice of 2013.

**Where the pass marks come from**

- **Timing:** on everyday speech, the aligner is [off by 14 ms on average][mfa26]. If it does as
  well on rap, 96% of syllables land on the right note. If it only does as well as [a 2026 method
  on sung English][sung], which places 75% of sounds within 50 ms, 77% do. Both figures come from a
  simulation on the seven transcriptions, and 85% lies between them.
- **Vowels:** a study [pulled apart two people talking at once][vowels]. In its two examples,
  single vowels were off by 11–12 Hz, but averages by only 1–6 Hz. So we use averages.
- **Bent words:** luck alone would reach 70% less than once in 100 tries.

**The catch in *Guilty Conscience 2*:** Slim raps in [a slightly distorted voice][gc2]. A computer
could tell the two apart by that effect alone, which would prove nothing. So we do three things:

1. Compare what the effect can't fake: pitch, speed, vowels and rhythm.
2. Put a similar effect on his real 1999 voice, to see what it changes.
3. Ask the better question: who is closer to the Slim of 1999, the Slim of 2024 or the Eminem of
   2024?

**Rules**

- **Beliefs first.** Until they are locked, we only look at how accurate the measurements are, and
  never at how the songs differ. One to add before locking: "On *Guilty Conscience 2*, Slim is an
  impression. He sounds more like the Eminem of 2024 than the Slim of 1999."
- **Private.** Songs and lifted voices stay on this computer, in a private Drive folder and in the
  Colab session. They are never in Git and never on the site.
- **One model first.** Only if the first test fails do we try other ways to lift out the voice.
- **As released.** We measure the voice on the record, with its effects and doubled takes.
- **Shouting waits for phase 7,** because it takes a few dozen lines judged by ear. A [voice
  quality model][vq] may help.

**Order of work**

1. Write the code, its tests with made-up sounds, and the voice step of the Colab notebook. That
   step runs on the Mac first, with a short made-up clip.
2. By hand: buy the tracks, lock the beliefs, and label five more songs: both *Guilty Conscience*
   songs, *My Band*, *Love the Way You Lie* and *The Monster*, 70 stanzas in all. *Rap Game* is
   already one of the 28 trial songs.
3. Run `prepare`, drag its folder into Drive, and run the notebook. It skips the questions that are
   already answered.
4. Run `score`, look at the results in `02_voice_pilot.ipynb`, and decide which parts of phase 7
   go ahead.

New on the Mac: the aligner in its own Conda environment, about 350 MB to download, and SwiftF0 and
Praat in `stan`. Trying out the notebook takes about 1.3 GB more, which is deleted afterwards.

### Phase 5: how he builds a verse

- **Rhyme:** first reproduce DopeLearning's measure, then build one that works by sound and
  catches near-rhymes and multi-syllable rhymes.
- **Speed:** words and syllables per second, and the fastest 15 and 30 seconds of each song.
- **Vocabulary:** a count comparable to The Pudding's, plus new words per album.
- **Swearing:** Werner's figures, using the study's own word list.
- **Smaller signals:** lines that quote his older songs, "I" against "you", how often he names
  himself, and how much of each song is hook.
- *Main picture:* a verse you can see and play.

### Phase 6: themes, people and personas

Three kinds of topic model, compared where they agree:

1. **An LLM-built codebook.** The main model drafts 20–30 themes from a sample, and we refine the
   definitions. It then labels every verse, giving the line that supports each label and a
   confidence score. The second model labels them too, which shows where two different models
   disagree. We check accuracy against 100 verses labeled by hand.
2. **BERTopic** on verse embeddings, using a small embedding model that fits in 8 GB. It shows
   topics over time and can split them by album or by solo versus guest.
3. **A classic baseline with tomotopy:** LDA, a variant that models year as a continuous variable
   (GDMR), and one that tracks how a theme's words drift (DTM).

On top of those:

- **Theme curves** with confidence intervals, set against the events in his life.
- **Turning points** detected automatically, so the data proposes its own eras to compare with
  the critics' eras.
- **Album fingerprints** that group albums by theme and style.
- **"What changed?" in plain English.** Following Zhong et al. (2024), an LLM proposes
  differences between eras in words, and each one is tested statistically.
- **Personas:** Slim, Marshall or Eminem for every verse, with the line that gives it away.
- **People:** a timeline of everyone he raps about, such as Kim, Hailie, Debbie, Proof, Dre, MGK,
  Mariah Carey and Benzino.
- **Collaborations:** networks of guests, producers, writers and hook singers over time. Guests on
  the same track are the control group, both for a "same-track showdown" and to see whether he
  raps differently as a guest.
- **Popularity:** play counts, page views and chart peaks, compared with themes and craft. These
  are correlations only, because singles get promoted.
- **Summaries:** on Colab, the main model writes a short summary of every song, album and era.
  These help us make sense of it all and give the site raw material.
- *Main pictures:* the river of themes and the people timeline.

### Phase 7: his voice across the career

Four songs per album would cost about $60 in the iTunes store, and the 11 studio albums sold there
about $160. It covers the *Relapse* accents, the shouting on *Recovery*, the claim that ringing in
his ears changed his voice, breathing, and beats and producers. Voice ID also double-checks who
raps what. *Main picture:* the voice map.

### Phase 8: the verdict

Can a model tell the three apart from words alone, from voice alone, from flow alone, and do those
agree? Which year does it give the 2024 Slim verses? Which of his selves do listeners play most?
Then the fan scorecard. *Main picture:* the line-up.

### Phase 9: the site

One chapter per clue, in the GitHub Pages portfolio, where it replaces the StanLyric page. The
music comes from official players, and the story is written by hand.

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
| [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it-qat-w4a16-ct), Google | Main reader: sections, themes, summaries | 23 GB |
| [Qwen3.8 27B](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4), Alibaba | Second opinion on the same songs | 20 GB |

Both are compressed versions, and both are free to use under the Apache 2.0 license.
[`run_models.ipynb`](../notebooks/run_models.ipynb) asks one after the other.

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
- **Size limit:** a model has to fit in the 40 GB of an A100.
- **Batch jobs only:** Colab's rules don't allow hosting web services, so the models run inside
  the notebook.

## 6. Checks

- [x] Speed against Guinness: about 3% low
- [x] Syllables against an expert's transcription of seven songs: the same in 99.4% of words
- [x] Lyric search: three to five words of a song bring it up first 83% of the time, and longer
  pieces 99% of the time
- [ ] Who raps what: 98% of lines right, judging by the songs labeled by hand
- [ ] Rhymes against the same transcription, and rhyme density against DopeLearning
- [ ] Vocabulary against The Pudding
- [ ] Profanity against Werner
- [ ] LLM labels against the hand-labeled verses
- [ ] Topics stable across reruns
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
4. **Audio:** shelved on 2026-12-29. Nothing in this project may cost money.
5. **Website stack:** SvelteKit.
6. **Archive:** everything in `archive/` stays local, with an ignore rule.
7. **Portfolio page:** a lyric search for now. The Stan site replaces it in phase 9.
8. **Fan beliefs:** start from a drafted list and edit it before seeing any results.

Still open:

- Which [ideas](IDEAS.md) come next?
- Is "Who is the real Slim Shady?" still the right thread, now that the voice is shelved?
- Should the two Benzino disses, *Nail in the Coffin* and *The Sauce*, count as official?
- The Genius token is free and can wait until phase 6. The Last.fm key isn't needed anymore, because
  ListenBrainz has play counts without one.

## 9. The repo

The old project is the commit before Stan's first one, tagged `stanlyric-final` on this computer.
Its files are in `archive/`, which Git ignores. Three of its ideas are worth carrying over,
rewritten small: checks for topic coherence and stability (`src/topic_modeling.py`), scoring of
distinctive words (`src/community_interpretability.py`), and Leiden clustering
(`src/embedding_communities.py`).

Still to do:

- Rename the GitHub repo to `stan`. GitHub redirects the old links.
- One old notebook in GitHub's history shows part of a song's lyrics in its output.

```text
stan/
|-- src/stan/     # sources, corpus, sections and ir, the lyric search; the rest to come
|-- notebooks/    # 01_corpus_audit, and run_models for Colab
|-- labels/       # labels made by hand: line numbers and names, no lyrics
|-- site/         # SvelteKit app, to come
|-- docs/         # PLAN.md, fan_priors.md, data_card.md; codebook.md to come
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
- [McAuliffe et al. (2026), Montreal Forced Aligner and the state of alignment][mfa26]
- [Vocal Music under Phoneme-Conditional Analysis (2026)][sung]
- [Stanley, Johnson and Brown (2025), speech separation and vowel formants][vowels]

[swift]: https://www.eurekalert.org/news-releases/1098931
[tupac]: https://www.rug.nl/news/2021/08/how-changing-his-accent-helped-rapper-2pac-to-forge-a-credible-west-coast-identity?lang=en
[mcflow]: https://github.com/Computational-Cognitive-Musicology-Lab/MCFlow
[gc2]: https://en.wikipedia.org/wiki/Guilty_Conscience_2
[sep]: https://github.com/nomadkaraoke/python-audio-separator
[mfa]: https://github.com/MontrealCorpusTools/Montreal-Forced-Aligner
[beat]: https://github.com/CPJKU/beat_this
[f0]: https://github.com/lars76/swift-f0
[redim]: https://github.com/PalabraAI/redimnet2
[kim]: https://huggingface.co/KimberleyJSN/melbandroformer
[praat]: https://github.com/YannickJadoul/Parselmouth
[mfa26]: https://arxiv.org/abs/2606.18466
[sung]: https://arxiv.org/abs/2608.30823
[vowels]: https://doi.org/10.1515/lingvan-2024-0152
[rapgod]: https://en.wikipedia.org/wiki/Rap_God
[store]: https://support.apple.com/guide/music/mus3e2346c2/mac
[vq]: https://huggingface.co/tiantiaf/wavlm-large-voice-quality
[itunes]: https://support.apple.com/guide/music/aside/glosf8b7af70/1.6/mac/26
[t1]: https://music.apple.com/us/album/1440866782?i=1440866926
[t2]: https://music.apple.com/us/album/1440866782?i=1440866925
[t3]: https://music.apple.com/us/album/1440871441?i=1440871842
[t4]: https://music.apple.com/us/album/1649858043?i=1649858049
[t5]: https://music.apple.com/us/album/1440734121?i=1440734130
[t6]: https://music.apple.com/us/album/1440734121?i=1440734138
[t7]: https://music.apple.com/us/album/1440819356?i=1440820363
[t8]: https://music.apple.com/us/album/1440871441?i=1440871785
[t9]: https://music.apple.com/us/album/1755022177?i=1755022508
[t10]: https://music.apple.com/us/album/1440558626?i=1440558628
[t11]: https://music.apple.com/us/album/1440819356?i=1440820081
[t12]: https://music.apple.com/us/album/1440724174?i=1440724391
[t13]: https://music.apple.com/us/album/1453196979?i=1453197254
[t14]: https://music.apple.com/us/album/1453196979?i=1453197253
[t15]: https://music.apple.com/us/album/1453196979?i=1453197256
[t16]: https://music.apple.com/us/album/1711706285?i=1711706957
[t17]: https://music.apple.com/us/album/1649858043?i=1649858319
