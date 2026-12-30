# Phase 5: quotes, speed, the crowd and a game

Planned and coded on 2026-12-30. [What is left](#what-is-left) needs the answers from Colab, the
locked beliefs, or you. The [project plan](PLAN.md) shows where this phase fits, and the ideas come
from [IDEAS.md](IDEAS.md).

This is round one of the "should do" ideas. Each part says something about single songs, so most of
it already works without the answers from Colab.

| | Part | The question | Main picture |
|---|---|---|---|
| A | **He quotes himself** | Which songs call back to older ones, and what for? | A web of arcs, from each quote to its source |
| B | **Speed and beat** | When he is fast, is it the beat or his mouth? | Every song by its beat, and by how much he fits into it |
| C | **What the crowd picked** | What if the listeners had chosen the singles? | Each album's songs by how often they are played |
| D | **Odd one out** | Can you tell which verse doesn't belong? | The game itself |

- [How ideas 5 to 12 are split](#how-ideas-5-to-12-are-split)
- [What goes on the site](#what-goes-on-the-site)
- [Before anyone looks at results](#before-anyone-looks-at-results)
- [A. He quotes himself](#a-he-quotes-himself)
- [B. Speed and beat](#b-speed-and-beat)
- [C. What the crowd picked](#c-what-the-crowd-picked)
- [D. Odd one out](#d-odd-one-out)
- [What is left](#what-is-left)
- [What the Colab run can change](#what-the-colab-run-can-change)
- [Left out on purpose](#left-out-on-purpose)
- [Round two, in outline](#round-two-in-outline)

## How ideas 5 to 12 are split

| Round | Ideas | Why |
|---|---|---|
| **One:** this phase | 11 He quotes himself, 12 Speed and beat, 7 What the crowd picked, 6 Odd one out | They describe single songs. They need only free data that we have or can get, and they get better with the answers from Colab |
| **Two:** [phase 6](#round-two-in-outline) | 8 The river of themes, 9 The cast, 10 Songs that changed him | They show change over the years. All three need the answers from Colab, the locked beliefs, and one table that they share: the themes of every song in order of release |
| Built in phase 4 | 5 Search by meaning | Only its move to the portfolio is left |

## What goes on the site

Every option below is built, because most of them come almost free with the main result. Then we
keep the best. Visitors don't scroll for long: in a look at [54,140 web stories][shorthand], fewer
people finished a story once it had more than eight sections. So each part gets **at most one
picture and one card**, and the whole site has about eight sections.

| | Picture | Cards to choose from |
|---|---|---|
| A | The web of quotes | The phrase he can't let go of. The song he wrote twice. The album he talks down most |
| B | Fast beat or fast mouth? | The fastest 15 seconds. Where in a song he speeds up. Him against his guests on the same beat |
| C | If the crowd had picked the singles | Never a single, yet a hit. What stans play on repeat. Love this hit? Try this deep cut |
| D | The game | Which song is this? You against the machines |

## Before anyone looks at results

**Lock the beliefs first.** A list of his fastest songs already gives away belief 15, and a list of
quotes gives away belief 18. So `build` and all the checks run at any time, but the steps that show
results for A and B refuse until [fan_priors.md](fan_priors.md) is locked. C and D touch none of the
beliefs.

**Belief 18 needs a decision.** Its test counts quotes per song. But a song on *The Death of Slim
Shady* had more than 400 older songs to quote, and one on *The Slim Shady LP* had about 40. So we
also count quotes per 100 older songs. The list should say which of the two decides.

**Write down your guesses.** Results are more fun when you called them first. These can go on the
list before you lock it:

| Guess | How the data answers |
|---|---|
| Which older song does he quote most? | The number of later songs that quote it |
| Does he save the fastest part for the end? | Where the fastest 15 seconds are, in songs he performs alone |
| Is he faster when he is angry? | Angry passages against the rest of the same song |
| Which song that was never a single do fans play most, album by album? | Plays, against what is usual for its place on the album |
| Do the funny songs or the serious ones last? | Plays inside each album, by mood |
| Which of his albums does he talk down most? | Later lines that name an album, checked by hand |

## A. He quotes himself

**How it works**

1. **Line up every two songs** and find the passage they share, the way biologists line up genes.
   Programs that find reprinted stories in old newspapers [do the same][passim]. A passage is a
   chain of words that both songs have in the same order. A shared word earns points for being rare
   in his songs, as in [a search for allusions in Latin poems][tesserae]: "the" earns 5, and a word
   he used once earns 18. A skipped or changed word costs 4.
2. **Keep the pairs with 50 points or more.** Half of all pairs get less than 23, and 99% get less
   than 41. Lines that repeat inside a song count once, and ad-libs don't count.
3. **Leave out what anyone might say.** If the five rarest shared words also turn up together in
   two or more of 36,418 songs by other artists, it is an everyday phrase.
4. **Set other versions apart,** such as *'97 Bonnie & Clyde* and *Just the Two of Us*. They are
   the songs he wrote twice.
5. **Count only what he performs himself,** in both songs. Until we know who raps what, that means
   the songs he performs alone.
6. **Ask what the quote is for.** Gemma and Qwen see both passages. They say whether it is a
   callback, a habit or luck, and what he does with it, in one sentence of our own words. The
   public picture shows that sentence instead of the lyrics.
7. **You check them** on a page with the two passages side by side: "Yes, I knew it", "Yes, and it's
   new to me", or "No, it's a habit or luck". What you say counts more than what the models say.

He also names his older songs and albums outright. A title counts if at most 20 songs by other
artists contain it, and only in later songs. That gives 156 mentions of 72 titles, and 46 mentions
of 10 albums. Many of these are ordinary words too, so they go through steps 6 and 7 as well.

**What the checks show**

- **It finds 9 of 14 callbacks that fans and critics have written about** ([1][complex],
  [2][badguy], [3][houdini], [4][killshot], [5][xxl], [6][guilty]):

  | Newer song | Older song | Points |
  |---|---|---|
  | *Houdini* | *Without Me*, *Just Lose It* | 158, 98 |
  | *Rap God* | *I'm Back* | 145 |
  | *Bad Guy* | *Criminal*, *Stan* | 102, 75 |
  | *Killshot* | *Stan* | 98 |
  | *So Far...* | *The Real Slim Shady* | 54 |
  | *So Much Better* | *Kill You*, *White America* | 54, 54 |

- **The five it misses** only borrow a sound, a title or a few changed words, as *Guilty Conscience
  2* does. They are in [`known.toml`](../src/stan/quotes/known.toml) with the others, each with its
  source, so the picture has them too.
- **It finds 150 quotes** of 119 phrases, across 174 songs. For now, 20 of them are surely between
  two passages of his own.
- **Luck explains at most one in five.** The same search between his songs and 209 songs by 16 other
  rappers gives 21% of what it gives among his own. Rappers quote each other too, so not all of that
  is luck. Asking for more points doesn't lower the share. Only checking them does.

**Also from the same code**

- Phrases that come back in three or more songs.
- The songs he wrote twice, with how much of them is the same.
- The albums he names, and whether he is proud or critical of them.
- Belief 18, counted both ways.

**It passes if** it still finds nine of the 14, and at least half of the 60 strongest quotes ring
true to you. If not, only the links that you confirmed go on the site.

*Skill on show:* sequence alignment, and measuring luck with other artists' songs.

## B. Speed and beat

**How it works**

1. **The fastest part.** Spread the syllables of each line evenly over its time. Then slide a window
   of 15 or 30 seconds along the song, and keep the fullest one. This works for all 399 songs with
   timed lines.
2. **The tempo, from AcousticBrainz.** It measured 380 of his songs before it stopped in 2022. Its
   site was down on 2026-12-30, so the numbers are saved in
   [`tempos.csv`](../src/stan/speed/tempos.csv). They are [public domain][acoustic]. It also has 12
   more songs under another recording, *Lose Yourself* among them. We can add those if the site
   comes back.
3. **The tempo, from the lyrics.** Lines tend to start at the same point in the bar. So we try every
   tempo from 60 to 120, and see at which one the lines fall into step. No recording is needed:

   ```python
   def strength(starts, beats):
       """How well some starts fall into step at each tempo, if there is one every so many beats."""
       period = 60 * beats / TEMPOS
       return np.abs(np.exp(2j * np.pi * starts[:, None] / period).mean(axis=0))
   ```

   Four beats count in full, and two and eight count half. In the 164 songs with timed words, the
   words count as well, at one, a half and a quarter of a beat.
4. **Trust a tempo if both agree** within 2%. Where AcousticBrainz has none, ours counts if it is at
   least 1.3 times as strong as the next best. Programs often [take double or half the
   tempo][octave], so we bring them all to between 60 and 120.
5. **Syllables per beat** follow from the two.

**What the checks show**

| Record | Ours | Published | |
|---|---|---|---|
| *Rap God*, words in 15 seconds | 98 | 97 | [Guinness][fastest] |
| *Rap God*, words in all | 1,541 | 1,560 | [Guinness][fastest] |
| *Rap God*, syllables in 16.45 seconds | 158 | 157 | [Wikipedia][rapgod] |
| *Majesty*, words in 12 seconds | 80 | 78 | [Guinness][fastest] |
| *Majesty*, syllables in 12 seconds | 125 | 123 | [Wikipedia][majesty] |
| *Godzilla*, words in 30 seconds | 217 | 225 | [Guinness][fastest] |
| *Godzilla*, words in 31 seconds | 222 | 224 | [Wikipedia][godzilla] |

- **The two tempos agree in 273 of 344 songs, or 79%.** Luck would give 9%.
- **311 songs have a tempo we trust,** and 165 of them are on his albums. The others stay in the
  lists of speed, but not in the picture with the beat.

**Main picture: fast beat or fast mouth?** Each song is a dot. Across is its tempo, up is how many
syllables he fits into a beat, and curves join the songs with the same syllables per second. A
second view asks whether a song is fast all the way or only in one burst.

**Also from the same code**

- The fastest 15 and 30 seconds of every song, and how many words he raps in it.
- Whether he saves the fastest part for the end.
- Whether he is faster when he is angry, inside the same song. This needs the moods from Colab.
- Him against his guests on the same beat. This needs to know who raps what.
- Once the beliefs are locked: belief 15, and the first half of belief 24. The other half needs the
  rhymes of phase 7.

**It passes if** every record above is within 5%, and at least 75% of the tempos agree.

**Careful:** in a song with guests, the fastest part may be theirs. Until we know who raps what, we
only say something about him from the 128 songs he performs alone.

*Skill on show:* finding the beat of a song from nothing but timestamps.

## C. What the crowd picked

**How it works**

1. **Plays** come from [ListenBrainz][plays], where people log what they listen to. Its data is
   [public domain][dumps]. It has a list of recordings for each of his three names: Eminem, D12 and
   Bad Meets Evil. A song often has several, 1,218 in all. We matched them by title and added up the
   plays. Listeners, and how often each of them plays a song, are those of the biggest recording,
   because the same people play several. ListenBrainz now asks for a free key for these lists, so
   the counts of 2026-12-30 are saved in [`plays.csv`](../src/stan/crowd/plays.csv).
2. **Compare songs only inside their album,** because a big album lifts all its songs.
3. **Allow for the place on the album.** The last song gets about a third of the plays of the first,
   and [Billboard saw the same][order]. A song's *pick* is how far it beats what is usual for its
   place. It is counted in doublings: 1 means twice the plays.
4. **Singles, chart peaks and US sales awards** come from Wikipedia's page of his singles, which we
   have already. A song counts as a single if the page lists it as one, or as a promotional one.
5. **What makes a song last?** Here we look only at the 164 songs that were never singles, because
   singles get promoted. We compare themes, moods, how much a song repeats itself, how unusual it
   is for him, and how fast it is. Earlier studies found that hits [repeat more][repeat] and
   [stand out from their genre][unusual].
6. **Beat luck.** Shuffle the plays inside every album 1,000 times. A theme only counts if it beats
   the best theme of 95% of the shuffles.

**What the checks show**

- **428 of 442 songs have at least 100 plays,** and so do 221 of the 222 album songs.
- **The plays agree with the charts.** Of his 16 US top-10 hits on the 12 albums, 14 are among the
  most played third of their album.
- **They agree with sales, too.** Inside an album, songs with more US sales awards have more plays:
  a rank correlation of 0.58, where 1 is the same order and 0 is none.
- **Allowing for the place helps.** *'Till I Collapse* was never a single, and Guinness calls it the
  [most streamed song on Spotify that never was one][till]. It comes second of the 164. Without
  allowing for its place, it would be thirteenth.
- **Only big effects will show.** A theme with 8 songs has to lift their plays by about 1.8 times to
  stand out, and one with 20 songs by about 1.4 times. "The crowd doesn't care" is a likely result,
  and a good one.

**Main picture: if the crowd had picked the singles.** One row for each album, with a dot for each
song by its pick. The real singles have a ring, and the crowd's own choices light up. It says how
many of the real singles the crowd would have kept. A second view shows what stans play on repeat.

**Also from the same code**

- Never a single, yet it went platinum. 62 of the 164 have a US award, gold or better.
- What stans play on repeat: plays per listener, against songs with about as many listeners.
- Love this hit? Try this deep cut: the closest song by meaning that few people play. This needs the
  vectors from Colab.

**It passes if** *'Till I Collapse* is in the top three of the 164, at least three in four of the
top-10 hits are in the most played third, and the awards agree at 0.5 or better.

**Say so on the site:** people who use ListenBrainz aren't the general public.

**Known gaps:** *Forever* gets about a sixth too few plays, because it is filed under Drake, and
*The Conspiracy Freestyle* gets none. Outside the albums, 23 songs miss more than a tenth of their
plays, most of them guest verses. So this part is only about the albums.

*Skill on show:* comparing like with like, and testing many things at once without fooling yourself.

## D. Odd one out

**How it works**

1. **Four cards, each with one of our sentences about a verse.** Three come from the same topic and
   from different songs. One comes from another topic. Find it. Luck is one in four.
2. **Three rounds for every topic,** in an order that never changes. Researchers
   [test topic models like this][tea], and [a later study][rounds] recommends this very form:
   whole texts, three of a kind and one that isn't.
3. **You play, and so do both models,** on the same rounds. `score` shows who did better, and which
   topics nobody can tell apart. Those stay out of round two.
4. **A second game: which song is this?** You get our sentence on a whole song and four titles, 40
   times. Only the 100 songs with the most listeners are in it, and no sentence has a word of its
   title.
5. **The same page becomes the mini-game on the site.** It has only our own sentences, no lyrics.

**How sure is a score?** With 80 rounds, it is right to within about 9 points. A gap of 25 points
between two players shows up 96% of the time, and one of 15 points 64% of the time.

**It passes if** you find the odd one out in at least two rounds of three. In the study, people were
right in almost 85% of rounds for a good model. If you score below half, the topics are too muddled
for round two, and we go with the list of themes instead.

**Play before you read the list of topics** that `python -m stan.meaning build` prints. It gives
some of the answers away.

*Skill on show:* testing a topic model with people, the way the field does it.

## What is left

The [README](../README.md#quotes-speed-and-the-crowd) has the commands. Everything below was
rehearsed with invented answers, on the real songs.

| | When | What |
|---|---|---|
| 1 | The first Colab run | Give it everything in `data/jobs`. That now has 90 short questions about quotes as well |
| 2 | After `stan.sections build` and `stan.meaning build` | Run `build` of `stan.quotes` and `stan.speed` again. Then songs with guests count too, and `score` of `stan.crowd` shows which themes and moods last |
| 3 | Before you study the topics | **Play odd one out.** The list of topics gives some of the answers away |
| 4 | After the quiz on pairs | The second, short Colab run, with `pairs.jsonl`, `quotes.jsonl` and `game.jsonl`. It skips what the models have answered already |
| 5 | Once the beliefs are locked | **Check the 60 strongest quotes** with `stan.quotes label`. The rest is optional. Then look at the results and pictures of A and B |
| 6 | At the end | **Choose** one picture and at most one card for each part |

## What the Colab run can change

| If the run shows that | Then |
|---|---|
| more than one description in ten is wrong | The themes in C and the game wait until that is fixed. A and B go on |
| topics made from the sentences are no good | C and D use whichever of the three methods did best |
| the models can't tell who raps what | A and B keep to the 128 songs he performs alone, plus those checked by hand |
| the models refuse the violent verses | We try a Mistral model for those songs, as the project plan says |

## Left out on purpose

- **Whom he quotes, and who quotes him.** We have only 209 usable songs by 16 big rappers, so a
  missing link would mean nothing.
- **Echoes of a melody or a beat.** They need recordings.
- **His longest stretch without a breath.** The times only show long pauses.
- **Triplets and exact rhythm.** The word times are too rough for that.
- **Predicting hits.** 217 songs are too few, and singles get promoted.
- **The Billboard file.** Wikipedia has the same peaks for all 112 songs that both list.

## Round two, in outline

Phase 6 gets its own plan like this one, once the answers are in and the beliefs are locked. All
three ideas read from one new table: how much of each song goes to each theme, in order of release.
That also takes the fourth way of finding topics, the list of themes.

| | Main picture | How | Also from the same code |
|---|---|---|---|
| 8 | **The river of themes** | Tap a theme to lay its stream flat, which [helped people read such charts right][stream]. Turning points are found by a program, and set against the events in his life | Which themes came back. The first and last time he raps about something |
| 9 | **The cast** | One lane for each person, colored by mood, with the 38 events above | Who appears together. How long someone stays on his mind |
| 10 | **Songs that changed him** | For each song: how new it is against the songs before it, and how much of that stays in the songs after. The method comes from [a study of speeches in the French Revolution][barron] | The songs that led nowhere. The year he changed most |

- **Luck** is the same picture with the songs in shuffled order.
- **It ends with the first scorecard** for the beliefs about what he raps about.
- **It goes in one package,** `src/stan/years/`, with the same steps.

[shorthand]: https://shorthand.com/the-craft/whats-working-content-data-dive/
[passim]: https://github.com/dasmiq/passim
[tesserae]: https://tesserae.caset.buffalo.edu/docs/api/details/methods
[complex]: https://www.complex.com/music/a/insanul-ahmed/eminem-mmlp-references
[badguy]: https://en.wikipedia.org/wiki/Bad_Guy_(Eminem_song)
[houdini]: https://en.wikipedia.org/wiki/Houdini_(Eminem_song)
[killshot]: https://www.billboard.com/articles/columns/hip-hop/8475302/eminem-machine-gun-kelly-decoding-killshot
[xxl]: https://www.xxlmag.com/eminem-easter-egg-the-death-of-slim-shady/
[guilty]: https://en.wikipedia.org/wiki/Guilty_Conscience_2
[acoustic]: https://musicbrainz.org/doc/AcousticBrainz
[octave]: https://archives.ismir.net/ismir2017/paper/000137.pdf
[fastest]: https://www.guinnessworldrecords.com/world-records/648150-fastest-rap-in-a-hit-single
[rapgod]: https://en.wikipedia.org/wiki/Rap_God
[majesty]: https://en.wikipedia.org/wiki/Majesty_(song)
[godzilla]: https://en.wikipedia.org/wiki/Godzilla_(Eminem_song)
[plays]: https://listenbrainz.readthedocs.io/en/latest/users/api/popularity.html
[dumps]: https://metabrainz.org/datasets/postgres-dumps
[order]: https://www.theunsignedguide.com/news/1853-how-album-track-order-affects-digital-music-consumption
[repeat]: https://iris.unibocconi.it/handle/11565/3955321
[unusual]: https://www.psychologicalscience.org/publications/observer/obsonline/to-climb-the-charts-write-lyrics-that-stand-out.html
[till]: https://www.guinnessworldrecords.com/world-records/709237-most-streamed-non-single-on-spotify
[tea]: https://papers.nips.cc/paper_files/paper/2009/hash/f92586a25bb3145facd64ab20fd554ff-Abstract.html
[rounds]: https://www.cambridge.org/core/journals/political-analysis/article/topics-concepts-and-measurement-a-crowdsourced-procedure-for-validating-topics-as-measures/F28DC93AFD4C8DE63CC235BC6D684257
[stream]: https://graphicsinterface.org/wp-content/uploads/gi2016-21.pdf
[barron]: https://arxiv.org/abs/1710.06867
