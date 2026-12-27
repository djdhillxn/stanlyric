# Stan: roadmap for the next round

**Draft, 2026-12-26.** Nothing here is built yet. Once we agree on it, it replaces sections 4,
5 and 7 of [PLAN.md](PLAN.md), and this file goes away.

## 1. One question to hold it together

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

An option for the site: tell it as letters from an obsessive fan who went through everything.
That is where the name Stan earns its place.

## 2. What the review found

### What is right

- **The song list is complete.** None of the official songs among 237 matching tracks in the
  iTunes store was missing. We have 442 songs and 52 skits.
- **We picked good lyrics.** 51 songs have three or more full wordings online. Switching to a
  more typical one would raise agreement by over one point in 8 of them, and by over three
  points in none.
- **The code is small and tested:** about 1,450 lines and 63 tests, with nothing left over from
  the old project.
- **The order is right.** Beliefs get written down before any trend is measured.

### What needs fixing

1. **Fixing one letter throws work away.** Labels and model answers only count for the exact
   text they were made from.
2. **The hand check has no finish line.** It lists all 301 songs with several performers.
3. **Skits are skipped as if they had no words.** LRCLIB has words for 50 of the 52.
4. **The word table covers 164 of 429 songs.** Its times are fine for speed but too rough for
   rhythm: 10.6% of the gaps between words are under 60 milliseconds, which nobody can rap.
5. **Counts depend on who typed the lyrics.** "'Cause", "cause" and "cuz" count as three words.
   Ad-libs (3.3% of words) and repeated lines (16.4% of lines) aren't marked.
6. **The Colab notebook runs one job per session,** though every start downloads 20 GB or more.

### What is missing

1. **How words sound.** Without sounds and syllables there is no rhyme and no real flow.
2. **His life.** There is no table of dated events to set the curves against.
3. **Links to the music.** MusicBrainz has a recording code for 390 of the 442 songs, which
   points to the exact recording on streaming services. We never asked for it.
4. **Audio.** Three fan beliefs are filed as "can't settle" because they are about sound.
5. **Results.** There is no analysis code yet.

One limit stays: 245 of the 429 songs have only one full wording online, so nothing can confirm
it. Where there is a second one, about 5% of the words really differ. Only audio can settle that.

## 3. What I tried before ranking anything

These were quick tests outside the repo. None of them measures a trend over time.

**Finding rhymes by sound works without audio.** [MCFlow][mcflow] is a set of 124 rap songs
transcribed by an expert, including seven of his. I taught a small rhyme finder on the 117 songs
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

**A free dictionary knows his vocabulary.** It has 96.4% of his words as written, and 97.9%
after simple fixes such as "-in'" to "-ing".

**He gets named in most songs.** 265 of 429 songs use at least one of his names: Slim or Shady
in 190, Marshall or Mathers in 88, Eminem or Em in 91. That gives the persona question evidence
to stand on.

**The old StanLyric corpus is no help as a comparison.** I looked for about 70 well-known rap
names and found some 330 songs among 36,545. The guests on his own songs are a better one: same
beat, same year, same track.

**You can see and hear flow without the recording.** I drew three verses from the
transcriptions and played their rhythm back as notes. *The Way I Am* repeats short, short, long
on every beat. The last eight bars of the first verse of *Lose Yourself* land the same two
rhymes on the same beats. *The Real Slim Shady*, from the same album as *The Way I Am*, has no
such pattern. Three songs prove nothing, but this is the kind of difference we are after.

**His voice is open ground.** I searched and found no acoustic study of it. The methods have
worked on others: [Taylor Swift's accent over her career][swift], and [2Pac's][tupac].

## 4. The phases, in order of priority

Phases 0 to 2 are built, though phase 2 still has to be run. Sizes are guesses, in working
sessions.

| | Phase | Why here | What we need from you | Size |
|---|---|---|---|---|
| 3 | **Solid ground:** refine what exists | Everything else stands on it | Commit, label 28 songs, run the models on Colab, lock the beliefs | 1–2 |
| 4 | **Voice pilot:** 12 songs | The riskiest idea, so find out early | The 12 songs, about $15 if you don't own them | 1–2 |
| 5 | **How he builds a verse** | First real results, and it needs no audio | Nothing | 2 |
| 6 | **Themes, people and personas** | The heart of the story | Approve the list of themes, label test verses | 3–4 |
| 7 | **His voice across the career** | What nobody has done. Only if phase 4 passes | More songs | 2–3 |
| 8 | **The verdict** | Puts the clues together | Your eye on the surprises | 1–2 |
| 9 | **The site** | The showpiece | A lot of your input | 3–5 |

- **If time runs short,** phases 3, 5, 6 and 9 make a complete story. The voice is what would
  make it one of a kind.
- **From phase 5 on, every phase ends with a rough version of its main picture.** That way we
  judge the storytelling as we go.
- **We plan one phase, build it, then plan the next.**

## 5. Phase 3 in detail: solid ground

**Goal:** richer data from the modules we already have, and hand work that you only do once.

| Step | What changes | Where | Done when |
|---|---|---|---|
| 1. A row for every word | Every song and skit gets a word table: as written, usual spelling, sounds, syllables, stress, ad-lib, repeated line, and time where known. Sounds come from the free [CMU dictionary][cmu]. A short hand-made list covers his slang, and the rest gets a guess that is marked as one | New `corpus/words.py`, in place of today's word table | Every word is there once, 97.5% have dictionary sounds, and syllable counts match the expert's for 95% of the words in his seven songs |
| 2. Skits | We look up their words too, and keep them out of the rap statistics | `corpus/lyrics.py`, `sections/sheets.py` | 50 skits have words, and no song's text has changed |
| 3. Work that survives small fixes | Labels and answers move to the corrected text when at least 95% of the words still match. The matching already exists for timing | `sections/splits.py`, `jobs.py`, reusing `corpus/lines.py` | A one-word fix keeps a song's label, and a rewritten verse drops it |
| 4. A finish line for checking | Your 28 songs show how often the models are wrong at each level of doubt. The page then lists only the songs needed to get 98% of lines right. The 27 songs with a version that names its performers count as free answers | `sections/score.py`, `sections/label.py` | With planted mistakes, it stops in the right place |
| 5. Several jobs per Colab session | One start answers every question file we give it | `run_models.ipynb` | The stand-in model finishes two jobs in one run |
| 6. Song facts | Recording codes and official links from MusicBrainz, and songwriters from Wikipedia for 84 more songs | `sources/musicbrainz.py`, `corpus/songs.py` | The audit notebook shows how many songs have each |
| 7. Life events | About 30 dated events with a source each: births, marriages, Proof's death, rehab, lawsuits, films, feuds, the long breaks | New `corpus/events.toml` | Every event has a date and a source, and you have checked the list |
| 8. Beliefs about sound | Tests for the three we had set aside, plus two claims of his own: that [worsening tinnitus][tinnitus] made him push more mid-range into his voice around *MMLP2*, and that he left no gaps to breathe | `docs/fan_priors.md` | You have edited the list and locked it |
| 9. Wrap-up | The audit notebook and data card cover the new tables, and this roadmap moves into `PLAN.md` | `docs/`, `notebooks/` | Tests pass, and no lyrics are in any tracked file |

### What you do, and when

1. **Before we start:** commit and push the phase 2 work.
2. **Any time:** label the 28 trial songs. No song's text changes in this phase, so nothing you
   do is lost.
3. **After step 6:** run the models on Colab. Please wait until then. The models use the
   songwriters to work out who raps what, and step 6 adds them for 84 songs.
4. **Before phase 5:** edit and lock the fan beliefs, and look over the life events.

## 6. Phase 4 in outline: the voice pilot

**Goal:** find out on 12 songs whether his voice can be measured well enough to carry a chapter.

| Songs | Why these |
|---|---|
| *The Real Slim Shady*, *The Way I Am*, *Rock Bottom*, *Lose Yourself*, *Not Afraid*, *Love the Way You Lie*, *The Monster* | An expert has written down their rhythm and sounds, so we have an answer key |
| *Guilty Conscience* | Its official a cappella and instrumental are on sale, so we can check how cleanly we lift out the voice |
| *Guilty Conscience 2* | [Slim and Eminem argue][gc2] in one recording. If his selves sound different anywhere, it is here |
| *3 a.m.* | The *Relapse* accent |
| *Rap God* | The speed test, with a Guinness figure to match |
| *My Band* | Six voices from D12 |

The steps: lift out the voice, time every sound, find the beat, measure pitch and vowels, and
recognize who is rapping.

| Test | Answer key | Pass mark |
|---|---|---|
| Is the voice clean? | The official a cappella | Pitch and vowels within 5% of the real thing |
| Is the timing right? | The seven transcriptions | 85% of syllables on the right sixteenth note |
| Do we know who is rapping? | Hand labels for *My Band*, *Love the Way You Lie* and *The Monster* | 95% of lines |
| Can we hear Slim apart from Eminem? | Hand labels for *Guilty Conscience 2* | None. It is our first look at the big question |

If the first three pass, phase 7 goes ahead. If not, we drop the voice chapter and lose nothing
else.

**Tools:** all free. [audio-separator][sep], the [Montreal Forced Aligner][mfa],
[Beat This!][beat], [SwiftF0][f0] and [ReDimNet][redim] have MIT licenses. A
[voice quality model][vq] has an OpenRAIL license.

**The music:** your own files, on your computer and in your private Colab only. We save
measurements, never audio, and none of it goes into Git or onto the site. Songs bought from the
iTunes store have [no copy protection][itunes]. Streaming downloads do, and we won't break it.

## 7. The later phases, in brief

**5. How he builds a verse.** Rhyme density, multi-syllable rhymes, speed, vocabulary, swearing,
and lines that quote his older songs. Checked against the published figures from Werner,
DopeLearning, The Pudding and Guinness. *Picture: the playable verse.*

**6. Themes, people and personas.** The three kinds of topic model from the current plan, a
persona for every verse with the line that gives it away, and everyone he mentions or works with.
Guests on the same track are the control group: same beat, same year, different rapper. The same
Colab session writes the short summaries of songs, albums and eras. *Pictures: the river of themes
and the people timeline.*

**7. His voice across the career.** Four songs per album would cost about $60 in the iTunes
store, and the 11 studio albums sold there about $160, unless you already own them. It covers
the *Relapse* accents, the shouting on *Recovery*, the tinnitus claim, breathing, and beats and
producers. Voice ID also double-checks who raps what. *Picture: the voice map.*

**8. The verdict.** Can a model tell the three apart from words alone, from voice alone, from flow
alone, and do those agree? Which year does it give the 2024 Slim verses? Which of his selves do
listeners play most? Then the fan scorecard. *Picture: the line-up.*

**9. The site.** One chapter per clue, in the portfolio, with official players for the music. You
write the story.

## 8. Left out on purpose

- Voice cloning, or any audio that pretends to be him.
- Ripping from YouTube or streaming services, and leaks.
- Off-the-shelf sentiment scores. They aren't built for rap, where an insult can be a joke.

## 9. Decisions

1. **The question:** is "Who is the real Slim Shady?" the right thread?
2. **The music:** do you own his songs as files or CDs? If not, is about $15 for the pilot fine?
   This can wait until phase 4.

Still open from before:

- Should the two Benzino disses, *Nail in the Coffin* and *The Sauce*, count as official?
- The GitHub repo still needs its new name.
- The free Genius and Last.fm keys can wait until phase 6.

[mcflow]: https://github.com/Computational-Cognitive-Musicology-Lab/MCFlow
[swift]: https://www.eurekalert.org/news-releases/1098931
[tupac]: https://www.rug.nl/news/2021/08/how-changing-his-accent-helped-rapper-2pac-to-forge-a-credible-west-coast-identity?lang=en
[cmu]: https://github.com/cmusphinx/cmudict
[tinnitus]: https://hiphop24x7.com/news/eminem-reason-behind-voice-flow-change-marshall-mathers-lp-2/
[gc2]: https://en.wikipedia.org/wiki/Guilty_Conscience_2
[sep]: https://github.com/nomadkaraoke/python-audio-separator
[mfa]: https://github.com/MontrealCorpusTools/Montreal-Forced-Aligner
[beat]: https://github.com/CPJKU/beat_this
[f0]: https://github.com/lars76/swift-f0
[redim]: https://github.com/IDRnD/redimnet
[vq]: https://huggingface.co/tiantiaf/wavlm-large-voice-quality
[itunes]: https://support.apple.com/guide/music/aside/glosf8b7af70/1.6/mac/26
