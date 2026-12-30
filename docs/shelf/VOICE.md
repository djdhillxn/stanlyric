# His voice (shelved)

Shelved on 2026-12-29, because nothing in this project may cost money, and this needs 17 tracks for
$21.93. The plan is kept here in case that changes. It was phases 4 and 7 of [the plan](../PLAN.md).

## The pilot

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

Each test opens its own part of the chapter, so one failure doesn't sink the rest. Only the first
is a must. It also shows how well his mid-range and his pauses survive, which beliefs 29 and 30
need. *Rap God* may add a bonus: if the record and its instrumental line up exactly, taking one
from the other leaves his real voice of 2013.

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
- **Shouting waits until after the pilot,** because it takes a few dozen lines judged by ear. A
  [voice quality model][vq] may help.

**Order of work**

1. Write the code, its tests with made-up sounds, and the voice step of the Colab notebook. That
   step runs on the Mac first, with a short made-up clip.
2. By hand: buy the tracks, lock the beliefs, and label five more songs: both *Guilty Conscience*
   songs, *My Band*, *Love the Way You Lie* and *The Monster*, 70 stanzas in all. *Rap Game* is
   already one of the 28 trial songs.
3. Run `prepare`, drag its folder into Drive, and run the notebook. It skips the questions that are
   already answered.
4. Run `score`, look at the results in `02_voice_pilot.ipynb`, and decide which parts of the
   chapter go ahead.

New on the Mac: the aligner in its own Conda environment, about 350 MB to download, and SwiftF0 and
Praat in `stan`. Trying out the notebook takes about 1.3 GB more, which is deleted afterwards.

## After the pilot: his voice across the career

Four songs per album would cost about $60 in the iTunes store, and the 11 studio albums sold there
about $160. It covers the *Relapse* accents, the shouting on *Recovery*, the claim that ringing in
his ears changed his voice, breathing, and beats and producers. Voice ID also double-checks who
raps what. *Main picture:* the voice map.

## What earlier studies found

We found no acoustic study of his voice. The methods have worked on others: [Taylor Swift's accent
over her career][swift], and [2Pac's][tupac].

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
