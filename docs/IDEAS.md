# Stan: ideas to pick from

Brainstorm, 2026-12-29. This is a menu, not a plan. Once the ideas are picked, [PLAN.md](PLAN.md)
gets rewritten around them. Everything here is free, apart from the Colab time we already have.

- [Short answers](#short-answers)
- [What quick tests showed](#what-quick-tests-showed)
- [The ideas, best first](#the-ideas-best-first)
- [How ideas 1 to 4 would work](#how-ideas-1-to-4-would-work)
- [Three ways to go](#three-ways-to-go)
- [Models, data and test searches](#models)

## Short answers

**Are we doing topic modeling?** Not yet. It was planned as phase 6, behind the cleanup, the rhymes
and the voice. With the voice shelved, it should come next. It doesn't have to wait until we know
who raps what: 128 of his songs have no guests at all, and that is plenty to start on.

**Reduce the dimensions first, or cluster first?** Reduce first, then cluster. Then reduce again,
only to draw the picture:

1. **Embed.** Turn every verse into a long list of numbers that stands for its meaning.
2. **Reduce.** UMAP squeezes those hundreds of numbers down to about five.
3. **Cluster.** HDBSCAN finds the groups and leaves out what fits nowhere.
4. **Name** each group, by its telling words or with a language model.
5. **Draw.** A separate UMAP or PCA goes down to two numbers. That picture is for looking at, never
   for clustering.

[UMAP's own guide][umap] uses it this way too. It warns that UMAP can split groups that belong
together, so we run it several times and check.

**PCA or UMAP for the picture?** Both, with a switch. Of the eight songs closest to any song, a flat
PCA picture keeps 28% close by. The best of six UMAP pictures keeps 54%. Luck would keep 6%. Even
UMAP misplaces almost half of them, so clicking a song should list its true neighbors.

**Can it find links that word search can't?** Yes. Take *Backstabber* (1996) and *Framed* (2017). By
meaning, each is the other's closest song. By shared words, they are only about 80th closest. Both
are crime stories with the police on someone's trail, told in different words. On average, fewer
than one of a song's five closest songs by meaning is also among its five closest by words. Not
every pair holds up: *Baby* and *Groundhog Day* have little in common that we can see.

**What about MIDI?** It is good for one small extra, not for a chapter. MIDI files exist for about 65
of his songs, and they are fan-made copies of the beats. Of the 61 we measured, 34 run longer than
two and a half minutes, and 19 stop within one. Only *Stan*, *Love the Way You Lie* and *Lighters*
have the whole song's words timed to the beat. Playing the files on the site would still be playing
his music.

**What is left of the voice plan for free?** How fast he raps, but not how he sounds:

- **Speed:** we already have line timing for 399 songs.
- **Beat:** AcousticBrainz measured the tempo of 380 songs before it closed, and 344 of them have
  line timing too. That gives syllables per beat.
- **Flow:** an expert transcribed seven of his songs.
- **His voice itself:** we found no free source. [Apple's free previews][apple] may only be used to
  promote its store, and [Deezer][deezer] doesn't allow building a database. So beliefs 26 to 30
  can't be tested for now.

## What quick tests showed

These ran outside the repo, on the 128 songs without guests, cut into 1,373 pieces of about eight
lines. They used older models: BERT, and the ones built into macOS. None of them looks at change
over time, because the [fan beliefs](fan_priors.md) aren't locked yet.

| Question | What happened | So |
|---|---|---|
| Reduce or cluster first? | Clustering the full vectors left 85–88% of verses without a group. After UMAP to five numbers, it was 28–35%. Reruns agreed well with three of the four kinds of vectors (0.80 to 0.84, where 1 is perfect), but not with the fourth (0.33) | Reduce first |
| Can we cluster the flat picture? | Reruns agreed only 0.15 to 0.44 | Never do that |
| Do word counts find topics? | NMF gave 20 topics. About two made sense: family, and his own names | A baseline only |
| Do embeddings of the lyrics? | 12 topics. Fathers and daughters, crime in the news, and childhood stories came out clean. The biggest was a mush of *life*, *world* and *feel* | Better, not good enough |
| Do the songs fall into groups? | 13 groups, with 11 of 125 songs left out, and reruns agreed 0.75. Some look right, such as six songs about never giving up. But songs with the same subject on Wikipedia landed together only 17% of the time, against 11% by luck | Promising, not proven |
| Does meaning beat shared words? | At telling whether two songs share a subject: 0.63 against 0.55, where 0.5 is guessing | A small but real gain |
| Does search by meaning help? | We wrote [16 searches](#test-searches), such as "a son who is furious at his mother". Word search put a right song first in 4 of them, BERT in 8, and both together in 11. BERT alone often missed badly | Yes, on top of word search |
| Can it tell Slim from Marshall? | With his names hidden, no better than guessing | Needs labels |
| Can it sort songs from joking to serious? | It put *Kim* among the jokes | Not yet |

**The lesson:** raw lyrics are hard, because of the jokes, slang and metaphors. An
[earlier fan project][nmf] ran NMF on 11 of his albums and found the topics obscure too. Better
clustering won't fix that. Better text and better embeddings might, which is why idea 1 comes first.

**The summer's embeddings can't be reused.** The text sent for each song began with its title and
artist, so songs were matched by name. *Lose Yourself* landed next to Daft Punk's *Lose Yourself to
Dance*. Only 63 of his songs were in there anyway.

**Not tested yet:** a modern embedding model, and describing a verse before embedding it.

## The ideas, best first

"New" means it isn't in the plan yet. Effort is a guess: small is one script or page, medium takes a
few, and large is a project of its own.

### Must do

These build on each other, so they make one phase.

| | Idea | What it gives | Effort | Needs |
|---|---|---|---|---|
| 1 | **A plain sentence for every verse** (new) | What each verse is about, who is in it, its mood, and whether the story is true or made up | Medium | One Colab run |
| 2 | **Topic modeling, four ways** | His themes, and which method finds them best | Medium | About 100 verses labeled by hand |
| 3 | **The map of his songs** (new) | Every song is a dot. Switch between PCA and UMAP, or click a song to see its neighbors | Small | |
| 4 | **Same song, different words** (new) | Pairs like *Backstabber* and *Framed*, each with a sentence on what they share | Small | A fan to say which pairs ring true |

### Should do

Cheap once the first four exist.

| | Idea | What it gives | Effort | Needs |
|---|---|---|---|---|
| 5 | **Search by meaning too** (new) | The lyric search in the portfolio also finds songs by what they're about, and lists similar songs | Medium | Idea 1, and a small model that runs in the browser |
| 6 | **Odd one out** (new) | A mini-game: four verses, one from another topic. It is also how researchers [test topic models][tea] | Small | A few rounds played by hand |
| 7 | **What the crowd picked** | Which themes made the charts, and which get played. About 115 of his songs were on the Hot 100, and 434 have play counts | Small | |

These measure change over time, so the beliefs have to be locked first.

| | Idea | What it gives | Effort | Needs |
|---|---|---|---|---|
| 8 | **The river of themes** | His themes from 1996 to 2026, with turning points | Medium | Ideas 1 and 2 |
| 9 | **The cast** | A timeline of the people he raps about: Kim, Hailie, his mother, Proof, Dre | Small | Idea 1 |
| 10 | **Songs that changed him** (new) | Which songs broke with his past, and stuck. The method comes from [a study of speeches in the French Revolution][barron], and we found nobody who has used it on lyrics | Small | Idea 2 |
| 11 | **He quotes himself** | A web of songs that quote older ones. 188 pairs share a rare run of six words, counting remixes and sequels | Small | |
| 12 | **Speed and beat** | Syllables per second and per beat | Medium | Tapping the tempo of the 19 songs on *The Death of Slim Shady*, which AcousticBrainz lacks |

### Nice extras

| | Idea | What it gives | Effort | Needs |
|---|---|---|---|---|
| 13 | **Eminem among 36,545 songs** (new) | The summer's atlas again, from lyrics only, with all his songs in it. Who sits next to him? | Medium | One Colab run |
| 14 | **Sliders** (new) | Slide his songs from joking to serious, or from gentle to violent | Small | A better model than the old ones |
| 15 | **See and hear his flow** | His rhythm on a grid, for the seven transcribed songs and the three timed MIDI files | Medium | |
| 16 | **The rhyme map** (new) | Which words he rhymes with which. Of 1,154 exact rhymes at line ends, 89% turn up in only one song | Medium | The rhyme finder from phase 5 |

### Worth it, but hard

| | Idea | What it gives | Effort | Needs |
|---|---|---|---|---|
| 17 | **Slim, Marshall or Eminem?** | The heart of the story | Large | Idea 1, and labels by hand |
| 18 | **Other rappers to compare with** (new) | Is it him, or is it just rap? | Large | Collecting lyrics all over again |

### Extreme: a lot of work for a little gain

| | Idea | Why it's last |
|---|---|---|
| 19 | **A wordplay finder** (new) | Models spot standard puns, but [small changes fool them][pun]. His are far from standard, and there is no answer key |
| 20 | **What fans say online** (new) | Years of forum posts to collect and clean, with each site's rules to follow |
| 21 | **Talk to Stan** (new) | A chatbot needs a server that costs money, or a big download for every visitor |

Out for now: anything that needs recordings. Out for good: a lyric generator and voice cloning.

## How ideas 1 to 4 would work

1. **On Colab:** Gemma and Qwen describe each verse in one sentence, without quoting it, and fill in
   a short form. Then an embedding model turns both the lyrics and the sentences into vectors.
2. **First checkpoint:** the new vectors have to beat the old models on the same tests. If they
   don't, we stop and rethink.
3. **On the Mac:** run the topic models, find the pairs and draw the map.
4. **Later:** once we know who raps what, run it again on all 429 songs with lyrics.

**One rule for the site:** embeddings of the lyrics stay private. Researchers [rebuilt 92% of short
texts][inversion] exactly from their embeddings, so publishing them could give the lyrics away.
Embeddings of our own sentences are fine, and so are lists of similar songs. That is one more reason
to start with idea 1.

**The four ways to find topics**

| | Method | What it shows |
|---|---|---|
| a | NMF on word counts | The classic baseline |
| b | [BERTopic][bertopic] on the lyrics: embeddings, UMAP, HDBSCAN | The standard recipe today |
| c | BERTopic on the sentences | Whether describing first helps. In [one study][summaries] it made topics more varied and about as coherent |
| d | A list of themes drafted by the model and edited by hand | The most readable. Without a person's help, such lists [come out too generic][llm] |

The first three can run now. The theme list waits for the locked beliefs, because it has to cover
them.

**The fair test**

- Songs that Wikipedia lists under the same subject should land together. 61 songs have a subject.
- The topics should match verses labeled by hand.
- Reruns should give the same topics.
- People should be able to spot the odd one out (idea 6).

**Why this is worth showing.** It covers embeddings, PCA, UMAP, HDBSCAN, classic and modern topic
models, labeling with language models, and above all, testing whether the topics are any good.
Companies use the same family of tools:

- [Snapchat][snap] finds topics in videos, watches for sudden jumps, and has a language model tidy up
  the result. That is close to idea 8.
- [Bloomberg][bloomberg] tracks topics in companies' earnings calls.
- [A study of S&P 500 reports][fin] got clear topics from BERTopic only with embeddings made for
  finance. Our tests hint at the same: the results changed a lot from one embedding to the next.

## Three ways to go

- **A. The core (recommended).** Ideas 1 to 4 as the next phase, then 5. It shows the most skill, and
  most of the other ideas build on it.
- **B. Quick win.** Ideas 3 and 4, and the list of similar songs from 5. These only need embeddings,
  so there is something to show soonest. The topics have to wait.
- **C. Story first.** Lock the beliefs, then do 1, 2, 8 and 9. The river of themes comes sooner, and
  the map later.

Any other mix of numbers works too.

## Models

[sentence-transformers](https://sbert.net) is still the right library, but its classic models are now
behind. The score is the average over eight English clustering tasks, from the [benchmark's own
files][mteb]. Higher is better.

| Model | Score | Size | License | Good for |
|---|---|---|---|---|
| [Qwen3-Embedding 8B][qwen8] | 58.6 | 15.1 GB | Apache 2.0 | Colab, first choice |
| [Qwen3-Embedding 4B][qwen4] | 57.5 | 8.0 GB | Apache 2.0 | Colab, lighter |
| [Harrier 0.6B][harrier], Microsoft | 56.7 | 1.2 GB | MIT | The Mac |
| [EmbeddingGemma 2][gemma], Google | 51.7 | 1.5 GB | Apache 2.0 | A browser, in a compressed version |
| [all-mpnet-base-v2][mpnet] | 46.6 | 0.4 GB | Apache 2.0 | The classic choice |
| [all-MiniLM-L6-v2][minilm] | 44.9 | 0.1 GB | Apache 2.0 | Small enough for a web page |

## Free data

| Source | Used for | Songs of his |
|---|---|---|
| Wikipedia's "Songs about…" categories | Checking topics | 61 with a useful subject |
| [Billboard Hot 100 file][charts] | Hits against album cuts | About 115 |
| [ListenBrainz][plays] | Play counts, without a key | 434 of 442 |
| [AcousticBrainz][acoustic] | Tempo. It was right for the six songs an expert had timed, once doubled values were halved. Its makers [closed it over quality][closing] | 380 of 442 |
| [MCFlow][mcflow] | Flow, written down by an expert | 7 |
| [The summer's MIDI dataset][midi] | Beats and some word timing | About 65 |

**Looked at and left out**

- [ReccoBeats][recco] has tempo and mood for his newest songs, but part of it comes from Spotify.
- [DALI][dali], a karaoke dataset, has three of his songs and is only available on request.
- ListenBrainz also lists songs that people play together. For *Mockingbird* and *Rap God*, those
  were mostly big hits by other artists.

## Test searches

The 16 searches from the quick test, with the songs that count as right. The mark to beat: a right
song first in 11 of them, and in the top five in 15.

| Search | Right songs |
|---|---|
| a son who is furious at his mother | *Cleanin' Out My Closet*, *My Mom* |
| a father telling his little girl that everything will be all right | *Mockingbird*, *Hailie's Song*, *When I'm Gone* |
| a murder suspect running from the police | *Framed*, *Backstabber* |
| mourning a best friend who died | *You're Never Over* |
| too poor to pay the bills | *Rock Bottom* |
| a boy who gets beaten up by a bully at school | *Brain Damage* |
| nobody can rap as well as I can | *Rap God*, *Greatest* |
| fans and reporters will not leave me alone | *The Way I Am* |
| depressed and addicted to pills | *Going Through Changes*, *Déjà vu* |
| angry about the president and the war | *Mosh*, *Square Dance*, *We as Americans* |
| you only get one chance to make it | *Lose Yourself* |
| a man who shoots into a crowd at a concert | *Darkness* |
| a teacher warning children about drugs | *The Kids* |
| a fan who wants revenge for his brother | *Bad Guy* |
| a serial killer at night | *3 a.m.*, *Music Box* |
| never give up, get back up and fight | *Survival*, *Phenomenal*, *Believe*, *Soldier*, *Rabbit Run* |

[umap]: https://umap-learn.readthedocs.io/en/latest/clustering.html
[apple]: https://performance-partners.apple.com/search-api
[deezer]: https://developers.deezer.com/termsofuse
[nmf]: https://github.com/jai-agrawal/eminem-lyrics
[inversion]: https://arxiv.org/abs/2310.06816
[tea]: https://papers.nips.cc/paper_files/paper/2009/hash/f92586a25bb3145facd64ab20fd554ff-Abstract.html
[barron]: https://arxiv.org/abs/1710.06867
[pun]: https://arxiv.org/abs/2509.12158
[bertopic]: https://github.com/MaartenGr/BERTopic
[summaries]: https://arxiv.org/abs/2410.09063
[llm]: https://arxiv.org/abs/2502.14748
[snap]: https://arxiv.org/abs/2604.27131
[bloomberg]: https://arxiv.org/abs/2507.07906
[fin]: https://arxiv.org/abs/2504.15683
[mteb]: https://github.com/embeddings-benchmark/results
[qwen8]: https://huggingface.co/Qwen/Qwen3-Embedding-8B
[qwen4]: https://huggingface.co/Qwen/Qwen3-Embedding-4B
[harrier]: https://huggingface.co/microsoft/harrier-oss-v1-0.6b
[gemma]: https://huggingface.co/google/embeddinggemma-2
[mpnet]: https://huggingface.co/sentence-transformers/all-mpnet-base-v2
[minilm]: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
[charts]: https://github.com/utdata/rwd-billboard-data
[plays]: https://listenbrainz.readthedocs.io/en/latest/users/api/popularity.html
[acoustic]: https://data.metabrainz.org/pub/musicbrainz/acousticbrainz/dumps/
[closing]: https://blog.metabrainz.org/2022/02/16/acousticbrainz-making-a-hard-decision-to-end-the-project/
[mcflow]: https://github.com/Computational-Cognitive-Musicology-Lab/MCFlow
[midi]: https://huggingface.co/datasets/asigalov61/Lyrics-MIDI-Dataset
[recco]: https://reccobeats.com/docs/documentation/terms-of-service
[dali]: https://github.com/gabolsgabs/DALI
