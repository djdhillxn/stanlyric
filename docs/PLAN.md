# Stan: project plan

Version 4, 2026-12-24. The decisions in section 8 are settled, and section 7 shows how far
the work has got.

Stan is a data-driven story of Eminem's lyrics from 1996 to 2026. It is built on a
new Eminem-only dataset and tracks what he raps about, how he raps it, and who he
raps with over time. Every method is scored against fan beliefs that we write down
before seeing any results. It ends as a scrollytelling website with
Spotify-Wrapped-style cards.

It is a fan project first. The checks only need to be good enough to keep the story honest.

## 1. Starting point

- **The existing code solves a different problem.** StanLyric is about 17K lines:
  lyric search, NMF topics, Cohere embeddings with Leiden communities, and Stanford
  OpenIE, all for 36.5K songs by many artists.
- **Its data doesn't carry over.** The corpus has only 68 Eminem songs, with no
  release dates, albums, credits or verse labels.
- **Hardware is an Apple M1 with 8 GB of RAM.** Small models run locally. LLMs and
  anything else heavy run on Google Colab.

## 2. The idea

Three questions, plus one that ties them together:

1. **What does he talk about, and how did that change?** Themes, personas, and the
   people in his songs.
2. **How does he say it?** Speed, rhyme and vocabulary.
3. **Who does he work with?** Guest artists, producers, and the singers on his hooks.
4. **The tie-in:** can an AI pipeline rediscover what fans believe, and catch where
   fans are wrong?

Earlier studies suggest the "known facts" are contested:

- **Werner (2022)** is the closest academic study: 211 album songs, about 148K words.
  Profanity fell across the three eras critics describe, from 19 to 16.5 to 14 per
  1,000 words. The study did not find the expected peak in family themes in 2009–2013,
  or a rise in political language in 2017–2020. We can revisit both with newer
  methods, and add *The Death of Slim Shady* and his guest verses.
- **DopeLearning (2015)** ranked Eminem 39th of 94 rappers on rhyme density. The
  authors noted that rappers like him, who bend pronunciation to make words rhyme,
  rank lower than expected. A measure that handles this would be a real contribution.
- **Vocabulary verdicts depend on the method.** The Pudding's count puts him mid-pack
  (4,494 unique words in his first 35,000). A Musixmatch study put him first (8,818
  unique words across his 100 longest tracks).

## 3. Data

### Scope

The scope is tiers 1–3. That came to 442 songs and 52 skits; the
[data card](data_card.md) has the details.

| Tier | What | Scope |
|---|---|---|
| 1. Albums | 12 studio albums (*Infinite*, 1996, to *The Death of Slim Shady*, 2024), bonus and deluxe tracks, *Slim Shady EP*. Skits are flagged | In |
| 2. Other official releases | Soundtracks (*8 Mile*, *Southpaw*, *Stans*), new songs on *Curtain Call*, *The Re-Up*, *Shady XV* and *Curtain Call 2*, plus D12 and Bad Meets Evil | In |
| 3. Guest verses | His verses on other artists' songs, through 2026 | In |
| 4. Unofficial | Leaks (including songs stolen from his studio and leaked in 2025), unreleased tracks, bootleg mixtapes | Out |

No new solo album had been announced as of mid-December 2026. The pipeline should
re-run cleanly when one arrives.

### Sources

| Source | What it gives us | Access | Status |
|---|---|---|---|
| LRCLIB | Lyrics with a timestamp on each line, and on each word for some songs | Open API, no key | In use |
| MusicBrainz | Track lists, first-release dates, credits | Open API, 1 request per second | In use |
| Wikipedia | Confirms which songs count; guests and producers MusicBrainz lacks; chart peaks | Open API | In use |
| Genius official API | Samples, page views, fan and artist annotations | Free token | Needs the token |
| Last.fm | Listener and play counts, mood tags | Free key | Needs the key |
| Labeling by hand | Who raps which verse, fan beliefs, a small test set | A few hours | Page ready, labels next |

Not used:

- **Genius song pages.** The official API doesn't return lyrics, and scraping the pages
  may violate Genius's terms. Lyrics come from LRCLIB instead.
- **Spotify.** New apps lost audio features in November 2024. The February 2026
  changelog removed `popularity`, and developer mode now requires Premium. Later
  changelogs were not checked.

### What the LRCLIB test showed

This test came before the corpus was built. It covered 18 songs released from 1999 to 2024.
The search returns at most 20 versions per song, so it looked at 360 versions, 350 of them
time-synced.

- **Coverage:** all 18 songs have time-synced lyrics.
- **Completeness:** word counts were within 1% of published figures for *Godzilla*
  (952 vs 959) and *Rap God* (1,547 vs 1,560).
- **Speed runs about 3% low, which is good enough for trends but not for record
  claims.** These are peak words per second, over 30 seconds for *Godzilla* and 15
  seconds for *Rap God*:

  | Song | Median version | Range | Guinness |
  |---|---|---|---|
  | *Godzilla* | 7.25 | 6.87–7.31 | 7.5 |
  | *Rap God* | 6.25 | 6.19–6.38 | 6.46 |

- **Hardly any verse labels:** none of the 360 versions mark sections or performers. In the
  finished corpus, 17 of the 429 songs with lyrics name a performer in a heading. For the rest
  we have to work out who raps what.
- **Versions are messy:** 31 of the 350 synced versions have timestamps that run past
  their own stated length. Picking a good version per song is a required step.
- **Word timing exists for 164 songs** in the finished corpus. With it, *Rap God*'s fastest
  15 seconds come to 100 words, against the 97 Guinness published.

### Design choices

- **The basic unit is a section** (a verse or hook) **plus who performs it.** Results
  roll up to song, album, year and era. This keeps guest verses and sung hooks out of
  "Eminem's themes" and makes solo-versus-guest comparisons possible.
- **Who raps what:** an LLM proposes sections and performers from the lyrics and credits.
  (Pauses in the timing don't line up with new stanzas, so the models don't see it.) The 301
  songs with more than one performer are then checked by hand on a labeling page, which shows
  the ones the models are least sure of first.
- **One version per song:** the explicit album version, dated by first official
  release. We compare LRCLIB's versions, keep the text they agree on, and reject any
  whose timestamps don't fit the song's length. That text is the only source of the words.
  Times are matched onto it, because some of the timing files are censored.
- **Lyrics stay local.** They are ignored by Git, with a pre-commit check as a
  backstop. The one exception is a private Colab session, where the models read them.
  Those notebooks are committed without outputs. The site shows only derived numbers and
  short quotes.
- **Storage:** DuckDB and Parquet, with raw API responses cached.

## 4. Analysis

### Models: open, on Google Colab

No paid AI services. Open-weight models do all the LLM work as batch jobs on a Colab GPU,
and we save their answers as tables.

| Model | Job | Download | GPU it should run on |
|---|---|---|---|
| [Gemma 4 31B](https://huggingface.co/google/gemma-4-31B-it-qat-w4a16-ct), Google | Main reader: sections, themes, summaries | 23 GB | A100, H100 or G4 |
| [Qwen3.8 27B](https://huggingface.co/RedHatAI/Qwen3.8-27B-INT4), Alibaba | Second opinion on the same songs | 20 GB | A100, H100 or G4 |
| [Mistral Small 4](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603-NVFP4), Mistral | Backup if the others refuse explicit lyrics | 71 GB | G4 |

All three are compressed versions, and all are free to use under the Apache 2.0 license.
[`run_models.ipynb`](../notebooks/run_models.ipynb) runs any of them.

- **Why Gemma leads:** it had the best score of any open model in LALA (October 2026), where
  experts graded answers about literature and language. It beat DeepSeek R1, which is more
  than 20 times its size. Qwen3.8 wasn't in that test.
- **Why Qwen3.8 is second, not Qwen4:** it runs on the same A100 as Gemma. Qwen4 needs an H100
  or G4, and no release of vLLM, the program that runs the models, supports it yet. We can add
  it when one does.
- **Pop culture:** Gemma scores highest of the three on this on the UGI leaderboard, and Qwen3.8
  lowest, so Gemma's word counts first.
- **Refusals are the main risk.** The same leaderboard rates willingness on touchy prompts out
  of 10. Gemma gets 1 to 2.5, Qwen3.8 gets 3 to 4, and Mistral Small 4 just over 4.
- **So the first job is a trial.** Each model splits the same 28 songs, about 100 verses,
  including some of the most violent. We compare refusals, and agreement with labels made by
  hand.
- **Size limit:** the largest GPU Colab offers has 96 GB. DeepSeek V4 Flash (160 GB) and
  anything bigger won't fit.
- **Plans:** a third-party guide says the H100 and G4 have needed Pro+ since August 2026.
- **Batch jobs only:** Colab's rules don't allow hosting web services, so the models run
  inside the notebook.

### A. Craft: how he says it

- **Speed:** words and syllables per second, and peak 15- and 30-second windows,
  tracked across his career.
- **Rhyme:** first reproduce DopeLearning's measure, then build one that catches
  near-rhymes and multi-syllable rhymes. Check it against verses marked by hand.
- **Vocabulary:** a count comparable to The Pudding's, plus new words per album.
- **Profanity:** reproduce Werner's figures as a sanity check.
- **Smaller signals:** "I" versus "you", how often he names himself (Slim, Shady,
  Marshall), how much of each song is hook, and skits.

### B. Themes over time: the core

We run three kinds of models and compare where they agree:

1. **An LLM-built codebook.** The main model drafts 20–30 themes from a sample, and we
   refine the definitions. It then labels every verse, giving the line that supports each
   label and a confidence score. The second model labels them too, which shows where two
   different models disagree. We check accuracy against 100 verses labeled by hand.
2. **BERTopic** on verse embeddings, using a small embedding model that fits in 8 GB.
   It shows topics over time and can split them by album or by solo versus guest.
3. **A classic baseline with tomotopy:** LDA, a variant that models year as a
   continuous variable (GDMR), and one that tracks how a theme's words drift (DTM).

On top of the models:

- **Theme curves** with confidence intervals.
- **Turning points** detected automatically, so the data proposes its own eras to
  compare with the critics' eras.
- **Album fingerprints** that group albums by theme and style.
- **"What changed?" in plain English.** Following Zhong et al. (2024), an LLM proposes
  differences between eras in words, and each one is tested statistically.

Views into the results:

- His personas (Slim, Marshall, Em) across his career.
- A timeline of people and feuds: Kim, Hailie, Debbie, Proof, Dre, MGK, Mariah Carey,
  Benzino and others.
- A web of songs that reference his own older songs.
- Song types: story, confessional, battle, anthem, comedy.
- Emotion labels from the LLM, compared with Last.fm tags.

### C. Collaborations

- Networks of guest artists, producers and writers over time.
- Hook singers across his career, such as Dido, Rihanna and Skylar Grey.
- Whether he raps faster, denser or about different things as a guest.
- A "same-track showdown": his verse against the host's on the same song.

### D. Popularity

Play counts, page views and chart peaks, compared with themes and craft. These are
correlations only, because singles get promoted.

### E. Fan beliefs, written down first

Before any modeling, we write about 20 testable claims, each with a way to measure it.
For example:

- Profanity falls over time.
- Kim fades from the lyrics after 2004.
- Addiction spikes in 2009–2010.
- Slim Shady returns in 2009 and "dies" in 2024.
- The critics-and-haters theme peaks with *Kamikaze*.
- Songs about his mother move from *Cleanin' Out My Closet* to *Headlights*.

Every method gets a scorecard: confirmed, contradicted or not detected. Any surprise
gets a close reading. Writing the list before seeing results is what makes "the AI
rediscovered it" an honest claim.

### F. Summaries

The main model writes a short summary of every song, album and era from the lyrics, credits,
dates and results above. These help us make sense of it all and give the site raw material.
The story on the site is written by hand.

### Checks

- [x] Speed against Guinness (about 3% low, see section 3)
- [ ] Profanity against Werner, using the study's own word list
- [ ] Rhyme density against DopeLearning
- [ ] Vocabulary against The Pudding
- [ ] LLM labels against the hand-labeled verses
- [ ] Topics stable across reruns
- [ ] Confidence intervals on every trend

## 5. Showcase

The main output is a scrollytelling website in the style of The Pudding. It goes in the
GitHub Pages portfolio, where it replaces the StanLyric page. The data work comes first:
phases 2 to 5 produce every file the site needs. Chapters:

1. Career timeline, including the 2005–2008 and 2014–2016 gaps
2. Theme river, 1996–2026
3. Slim vs Marshall vs Em
4. The people in his songs, and his feuds
5. Speed charts, and rhyme highlighting on short excerpts
6. Collaboration network with a time slider
7. Fans vs data: the scorecard
8. Stan Wrapped: a card per album, plus "pick your 5 favorite songs" for a shareable
   personal card (persona mix, era, top theme, speed and rhyme percentiles)

The suggested stack is SvelteKit with D3 and Scrollama, fed by small lyric-free data
files exported from Python. The alternatives are Observable Framework, which feels more
like a dashboard, and Quarto, which is closest to notebooks.

Other outputs are the analysis notebooks, a blog-style write-up, and possibly a workshop
paper on using fan beliefs written in advance to evaluate topic models over time.
Venues to check: NLP4MusA (last held March 2026), ISMIR late-breaking demos, and
Computational Humanities Research.

## 6. Repo reset

Done on 2026-12-24, except the last two steps:

1. The old project is the commit before Stan's first one, tagged `stanlyric-final` on this
   computer.
2. Its files are in `archive/`, which exists only on this computer. Git ignores the folder.
3. Its code is gone from `main`.
4. The old data files are out of GitHub's history. **Still to do:** one old notebook there
   shows part of a song's lyrics in its output.
5. **Still to do:** rename the GitHub repo to `stan`. GitHub redirects the old links.

Ideas to carry over, rewritten small:

| Idea | From |
|---|---|
| Topic coherence, diversity and stability checks | `src/topic_modeling.py` |
| Distinctive-word scoring | `src/community_interpretability.py` |
| Resumable LLM labeling | `src/hierarchy_labeling.py` |
| Leiden clustering | `src/embedding_communities.py` |
| Handling duplicate songs and versions | `src/data.py` |

Dropped: lyric search and its evaluation, the Hugging Face downloader, OpenIE with Java
and CoreNLP, the Flask explorer, and the community hierarchy.

Layout:

```text
stan/
|-- src/stan/     # sources, corpus and sections now; craft, themes, people, network, export to come
|-- notebooks/    # run_models for Colab; 01_corpus_audit now, up to 07_fan_beliefs_scorecard
|-- labels/       # labels made by hand: line numbers and names, no lyrics
|-- site/         # SvelteKit app, to come
|-- docs/         # PLAN.md, fan_priors.md, data_card.md; codebook.md to come
|-- tests/
|-- data/         # local only
`-- archive/      # local only: old StanLyric files
```

Tooling: `uv`, Python 3.12, ruff, pytest and DuckDB. The PyStan library also imports as
`stan`, which only matters if we ever use it.

## 7. Roadmap

Sizes are guesses, in working sessions.

| Phase | Done when | Size | Status |
|---|---|---|---|
| 0. Reset and fan beliefs | Repo archived, renamed and set up; `docs/fan_priors.md` written and locked | 1 | Set up. Beliefs drafted, waiting for a fan's edits; repo not renamed yet |
| 1. Collect | Song table with dates and credits; at least 95% of album songs have lyrics and timing; coverage report | 2–3 | **Done 2026-12-24:** 100% have lyrics, 98.2% have timing |
| 2. Structure | Colab notebook working and models tried out; every song split into sections with performers; 100 verses labeled by hand | 2 | Code ready 2026-12-24. Next: run the trial on Colab and label its 28 songs |
| 3. Craft | Speed, rhyme, vocabulary and profanity numbers checked against earlier studies | 2 | |
| 4. Themes over time | All three model types, eras, personas and people; first scorecard | 3–4 | |
| 5. Collaborations, popularity and summaries | Networks, solo-versus-guest comparison, popularity; song, album and era summaries; data files ready for the site | 2 | |
| 6. Showcase | Site live in the portfolio with chapters and Wrapped cards | 3–5 | |

## 8. Decisions

All settled on 2026-12-24.

1. **Scope:** tiers 1–3. Leaks and unreleased songs are out.
2. **Who raps what:** an LLM proposes it, and songs with more than one performer are checked
   by hand.
3. **LLM:** open-weight models on Google Colab, and no paid AI services. Section 4 has the
   picks.
4. **Website stack:** SvelteKit.
5. **Archive:** everything in `archive/` stays local, with an ignore rule.
6. **Old portfolio page:** the Stan site replaces the live StanLyric page.
7. **Fan beliefs:** start from a drafted list and edit it before seeing any results.

Accounts needed along the way: a Genius API token and a Last.fm API key, both free.

## 9. References

- [Werner (2022), stylistic development in Eminem's lyrics](https://fis.uni-bamberg.de/handle/uniba/55336)
- [DopeLearning, Malmi et al. (2015)](https://arxiv.org/abs/1505.04771)
- [Zhong et al. (2024), Explaining Datasets in Words](https://arxiv.org/abs/2409.08466)
- [Comparison of LLM topic models (2025)](https://arxiv.org/abs/2502.14748)
- [BERTopic: topics over time](https://maartengr.github.io/BERTopic/getting_started/topicsovertime/topicsovertime.html)
- [The Pudding: vocabulary in hip hop](https://pudding.cool/projects/vocabulary/)
- [Guinness: largest vocabulary](https://www.guinnessworldrecords.com/world-records/405827-largest-vocabulary-for-a-recording-artist)
- [Guinness: Eminem's fastest verses](https://www.guinnessworldrecords.com/news/2023/10/eminem-the-fastest-rapper-of-all-time-can-spit-out-7-5-words-per-second-759386)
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
- [Colab GPUs and plans, a third-party guide](https://fastero.com/blog/google-colab-gpu)
