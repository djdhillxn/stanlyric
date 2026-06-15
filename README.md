# StanLyric

**StanLyric** is an offline-first lyric information-retrieval and NLP project.
Give it a remembered line, even an incomplete one, and it ranks the most likely
songs with BM25. The same clean corpus also supports interpretable topic modeling.
Stanford OpenIE can additionally turn selected lyrics into provenance-rich
narrative graphs.

<!-- 
-**StanLyric** is an offline-first lyric fragment search and song identification
-project. Give it a remembered line, even an incomplete one, and it ranks the most
-likely songs with BM25.
 -->
The project follows the full retrieval story: selectively download lyric data,
prepare a canonical corpus, build and evaluate an index, search from Python or a
notebook, and export the same search engine as a static browser artifact for a
portfolio site.

## What It Does

- Discovers and selectively downloads likely lyric files from Hugging Face.
- Reads CSV, JSONL, JSON, Parquet, Pickle, and directories of lyric text files.
- Normalizes raw lyrics, audits duplicate song identities, and writes a clean canonical
  Parquet corpus.
- Builds a self-contained BM25-Okapi index.
- Returns ranked songs, matched terms, snippets, scores, and source information.
- Evaluates retrieval with synthetic lyric fragments and standard ranking metrics.
- Builds a shared sparse TF-IDF representation for downstream NLP.
- Selects and fits an interpretable NMF topic model using coherence, diversity,
  stability, reconstruction error, and manual inspection.
- Extracts subject-relation-object triples with Stanford OpenIE and builds
  heterogeneous artist-song-phrase narrative graphs.
- Exports a static JSON index that runs entirely in the browser.
- Supports public metadata-only and local full-lyrics export modes.

## Repository Layout

```text
stanlyric/
|-- assets/
|   `-- json/stanlyric/             # portfolio-ready web index copies
|-- data/
|   |-- raw/                        # downloaded source data
|   |-- processed/
|   |   |-- corpus.parquet
|   |   |-- stanlyric_bm25.pkl
|   |   |-- stanlyric_web_index_without_lyrics.json
|   |   `-- stanlyric_web_index_with_lyrics.json
|   `-- sample_lyrics.csv           # tiny smoke-test corpus
|-- notebooks/
|   |-- 01_bm25_song_identifier.ipynb
|   |-- 02_nmf_topic_modeling.ipynb
|   |-- 03_nmf_topic_exploration.ipynb
|   |-- 04_openie_narrative_graph.ipynb
|   `-- 05_full_openie_colab.ipynb
|-- java/
|   `-- StanLyricOpenIE.java         # small CoreNLP API bridge
|-- outputs/
|   |-- evaluation/                 # retrieval evaluation tables and plots
|   |-- topic_modeling/             # NMF models, metrics, topics, and profiles
|   |-- topic_analysis/             # topic, song, and artist exploration tables
|   `-- openie_graph/               # triples and graph interchange artifacts
|-- scripts/
|   |-- discover_hf_files.py
|   |-- download_data.py
|   |-- prepare_corpus.py
|   |-- build_index.py
|   |-- search.py
|   |-- evaluate.py
|   |-- train_nmf_topics.py
|   |-- setup_stanford_openie.py
|   |-- build_narrative_graph.py
|   `-- export_stanlyric_web.py
|-- src/
|   |-- bm25.py
|   |-- data.py
|   |-- evaluation.py
|   |-- hf_download.py
|   |-- search.py
|   |-- text.py
|   |-- openie_graph.py
|   |-- topic_analysis.py
|   |-- topic_modeling.py
|   `-- visualization.py
|-- tests/
|-- pyproject.toml
|-- requirements.txt
`-- README.md
```

## Setup

Run commands from the repository root so the scripts and notebook resolve the
local `src` modules directly:

```bash
cd stanlyric
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Restart the notebook kernel after changing source modules so imports reflect the
latest code.

## Quick Smoke Test

The included sample exercises corpus preparation, indexing, and search:

```bash
python -m scripts.prepare_corpus \
  --input data/sample_lyrics.csv \
  --output data/processed/sample_corpus.parquet

python -m scripts.build_index \
  --corpus data/processed/sample_corpus.parquet \
  --output data/processed/sample_bm25.pkl

python -m scripts.search \
  --index data/processed/sample_bm25.pkl \
  --query "one shot one opportunity seize everything" \
  --top-k 3
```

## Main Workflow

The Lyrics-MIDI repository is large, so begin by inspecting likely lyric files
instead of downloading the complete repository:

```bash
python -m scripts.discover_hf_files --top 25
python -m scripts.download_data --dry-run
```

Download the highest-ranked candidate, or select a file reported by the dry run:

```bash
python -m scripts.download_data

python -m scripts.download_data \
  --filename "PATH/SHOWN/BY/DRY_RUN.parquet"
```

Prepare the canonical corpus and build the index:

```bash
python -m scripts.prepare_corpus \
  --input data/raw/YOUR_DOWNLOADED_FILE \
  --output data/processed/corpus.parquet

python -m scripts.build_index \
  --corpus data/processed/corpus.parquet \
  --output data/processed/stanlyric_bm25.pkl
```

Corpus preparation is deliberately split into two stages. `prepare_corpus`
normalizes the source into the six-column StanLyric schema without hiding duplicate
records. `clean_corpus` then:

- removes blank/unknown artists and blank titles;
- collapses exact lyric copies using the most credible artist/title label;
- groups case-, punctuation-, and accent-normalized artist-title identities;
- keeps the most complete, least malformed transcription in each identity group;
- preserves explicitly named live, remix, acoustic, demo, and similar versions.

For the current Lyrics-MIDI source file, this reduces 47,474 prepared rows to
36,545 clean song documents. The CLI prints an audit report for every removal
category before saving `corpus.parquet`.

The cleaning policy can be relaxed for experiments:

```bash
python -m scripts.prepare_corpus \
  --input data/raw/YOUR_DOWNLOADED_FILE \
  --keep-unknown-artists \
  --keep-missing-titles \
  --no-exact-lyric-deduplication \
  --no-song-identity-deduplication
```

Search and evaluate it:

```bash
python -m scripts.search \
  --index data/processed/stanlyric_bm25.pkl \
  --query "look if you had one shot or one opportunity" \
  --top-k 10

python -m scripts.evaluate \
  --index data/processed/stanlyric_bm25.pkl \
  --n-queries 500 \
  --top-k 10
```

Evaluation tables and plots are written to `outputs/evaluation/`.

## Notebook Workflow

The notebooks keep retrieval and topic modeling as separate, reproducible
experiments:
<!--
-Open `notebooks/01_bm25_song_identifier.ipynb` from the repository root. It walks
-through dataset discovery, selective download, corpus preparation, an explicit
-deduplication audit, index building, search explanation, visualization, and
-synthetic evaluation.
-->
- `01_bm25_song_identifier.ipynb` covers dataset discovery, corpus preparation,
  deduplication, BM25 search, explanations, visualization, and evaluation.
- `02_nmf_topic_modeling.ipynb` builds shared TF-IDF features, searches for the
  topic count, inspects topics and representative songs, and saves the selected
  NMF model.
- `03_nmf_topic_exploration.ipynb` loads the saved model without retraining it,
  enumerates all topics, and builds complete song and artist profiles.
- `04_openie_narrative_graph.ipynb` extracts and audits Stanford OpenIE triples,
  then builds a reusable lyric narrative graph with full evidence provenance.
- `05_full_openie_colab.ipynb` runs the resumable full-corpus extraction and
  disk-backed graph assembly on Google Colab with Drive checkpoints and logs.

Search results include:

- rank, document ID, title, and artist;
- BM25 score and corpus score percentile;
- matched terms and a lyric snippet;
- source and retrieval method;
- full lyrics when explicitly requested.

The reported `confidence` is a top-k relative softmax score. It is useful for
comparing candidates for one query, but it is not a calibrated probability.

## Evaluation

StanLyric samples fragments from known songs, hides the source song ID, retrieves
the top candidates, and measures where the original song reappears.

The evaluation reports Hit@1, Hit@3, Hit@5, Hit@10, Recall@10, MRR@10, NDCG@10,
median found rank, and miss rate. In this one-relevant-song setup, Recall@10 and
Hit@10 are equivalent.

## NMF Topic Modeling

Run the complete topic-count search outside the notebook with:

```bash
python -m scripts.train_nmf_topics \
  --corpus data/processed/corpus.parquet \
  --output-dir outputs/topic_modeling \
  --topic-counts 20,30,40,50,60 \
  --seeds 42,123
```

The shared representation contains 36,545 songs and 30,000 retained unigram and
bigram features. The first full-corpus search selected **40 topics**: it produced
the highest mean NPMI coherence (`0.1711`), topic diversity of `0.86`, and
cross-seed topic stability of `0.8975`. The final selected-seed model converged in
193 iterations.

The analysis writes:

- `stanlyric_nmf_model.joblib`: fitted TF-IDF vectorizer and NMF model;
- `nmf_model_selection.csv` and `nmf_run_metrics.csv`: candidate metrics;
- `nmf_topic_terms.csv`: ranked terms for each selected topic;
- `nmf_representative_songs.csv`: strongest songs for manual topic inspection;
- `nmf_document_topics.parquet`: top-three topic weights for every song;
- `nmf_config.json`: reproducible feature and model settings.

The current topics include recognizable components around mortality, sky and
weather, heartbreak, rock, dance, homecoming, loneliness, and Spanish-language
lyrics. Some components remain lexical rather than fully conceptual, which is
retained as an explicit target for later preprocessing and coherence experiments.

### Topic Exploration

The third notebook reconstructs the full `36,545 x 40` document-topic matrix from
the saved vectorizer and model. Because raw NMF weights are not probabilities, it
normalizes each song's topic weights to sum to 100% before presenting them as
relative topic percentages.

The analysis includes:

- all 40 topics with top terms, corpus prevalence, and strongest songs;
- dominant-topic and top-three-topic concentration across the corpus;
- complete profiles for Eminem's `Lose Yourself` and Sting's `Desert Rose`;
- Eminem and Sting artist profiles using mean song-level topic shares;
- topic lift against the corpus and representative songs for each artist;
- a direct thematic comparison between the two artists.

The compact tables are saved under `outputs/topic_analysis/`. A typical song is
thematically mixed: the median dominant component represents about 25% of topic
mass, while the median top-three components represent about 56%.

## OpenIE Narrative Graph

This workflow uses
[Stanford CoreNLP 4.5.10](https://stanfordnlp.github.io/CoreNLP/download.html)
and its [OpenIE annotator](https://stanfordnlp.github.io/CoreNLP/openie.html) as a
pretrained, unsupervised baseline. It does not require hand-labeled lyric triples.
Install a Java 17 runtime, then download the pinned CoreNLP distribution once:

```bash
conda install -n garage -c conda-forge openjdk=17
python -m scripts.setup_stanford_openie
```

CoreNLP is extracted under the Git-ignored `.tools/` directory and occupies about
487 MB. Build the default demonstration graph for `Lose Yourself`, `Desert Rose`,
and `Smooth Criminal` with:

```bash
python -m scripts.build_narrative_graph
```

Select different songs by repeating `--song`:

```bash
python -m scripts.build_narrative_graph \
  --song "Eminem|Lose Yourself" \
  --song "Sting|Desert Rose"
```

For staged corpus experiments, use `--all-songs --max-songs N`. A complete
36,545-song OpenIE run is much heavier than the three-song baseline, so scale it
in measured batches before committing to the full corpus.

The corpus-scale runner is resumable and uses disk-backed graph assembly:

```bash
python -m scripts.build_full_narrative_graph \
  --corpus data/processed/corpus.parquet \
  --output-dir outputs/openie_graph_full \
  --batch-songs 500 \
  --workers 2 \
  --java-memory 2g
```

Completed batches are detected from their saved reports and Parquet partitions,
so the same command resumes after an interruption. The full-corpus representation
is `narrative_graph.sqlite` plus `narrative_graph_nodes.parquet` and
`narrative_graph_edges.parquet`. This avoids loading a potentially multi-million
edge NetworkX graph into memory. Raw triples, accepted triples, and lyric
sentences remain available as partitioned Parquet datasets in the same directory.
GraphML and browser JSON remain appropriate for selected song or neighborhood
subgraphs rather than the entire corpus.

### Google Colab Full Run

Use `notebooks/05_full_openie_colab.ipynb` for the publishable full-corpus run.
The notebook keeps code and temporary work on Colab's fast `/content` disk while
writing checkpoints, logs, and final graph artifacts to Google Drive.

Only source code and the notebook need to move through Git. Upload
`data/processed/corpus.parquet` separately to:

```text
MyDrive/stanlyric_colab/data/corpus.parquet
```

Do not commit `.tools/`, `outputs/openie_graph_full/`, or the full graph files.
Those paths are generated, potentially large, and ignored by Git.

The extraction and assembly are separate commands. The notebook constructs these
commands, but their essential form is:

```bash
python -u -m scripts.build_full_narrative_graph \
  --corpus /content/drive/MyDrive/stanlyric_colab/data/corpus.parquet \
  --corenlp-dir /content/stanlyric/.tools/stanford-corenlp-4.5.10 \
  --output-dir /content/drive/MyDrive/stanlyric_colab/outputs/openie_graph_full \
  --scratch-dir /content/stanlyric_openie_scratch \
  --batch-songs 500 \
  --workers 4 \
  --java-memory 2g \
  --extract-only

python -u -m scripts.build_full_narrative_graph \
  --corpus /content/drive/MyDrive/stanlyric_colab/data/corpus.parquet \
  --corenlp-dir /content/stanlyric/.tools/stanford-corenlp-4.5.10 \
  --output-dir /content/drive/MyDrive/stanlyric_colab/outputs/openie_graph_full \
  --batch-songs 500 \
  --assembly-work-dir /content/stanlyric_graph_assembly \
  --assemble-only
```

Stanford OpenIE does not use the GPU. Start with two workers on a standard
12-16 GB runtime, four on a roughly 20-40 GB high-RAM runtime, and at most six
on substantially larger runtimes. Each worker loads an independent CoreNLP JVM,
so setting workers equal to all available CPU cores can exhaust RAM.

The runner displays `tqdm` batch progress with elapsed time, throughput, ETA,
passages, accepted triples, and skipped passages. It also saves:

- timestamped run logs under `logs/`;
- detailed CoreNLP output under `logs/java/`;
- per-batch metrics under `batch_reports/`;
- any unrecoverable passage IDs under `skipped_passages/`;
- a reproducibility manifest and final extraction report.

Rerunning the extraction command resumes from completed partitions. The Colab
notebook also creates `openie_diagnostics.zip`, containing logs and reports but
not lyrics or graph data, for lightweight debugging.

The lyric-aware layer:

- groups neighboring lyric lines into parser-friendly pseudo-sentences;
- removes section labels and pure vocalizations;
- extracts repeated passages once while preserving chorus occurrence counts;
- rejects malformed, low-confidence, overlong, and all-pronoun relations;
- scopes narrator, addressee, and third-person pronouns to each song;
- keeps source sentence, line, song, artist, confidence, repetition, question,
  and negation provenance on accepted triples.

The current three-song baseline contains 67 unique lyric passages, 211 raw
extractions, 194 accepted extraction rows, and 146 collapsed per-song triples.
These form a graph with 139 nodes and 283 edges.

Artifacts under `outputs/openie_graph/` include:

- Parquet tables for prepared sentences, raw triples, and accepted triples;
- CSV node and edge tables for inspection;
- `narrative_graph.graphml` for Gephi and other graph tools;
- `narrative_graph.json` for a future browser visualization;
- `openie_extraction_report.json` for reproducible filter diagnostics.

OpenIE confidence measures extraction confidence, not truth. Lyrics are poetic,
fragmentary, and often ambiguous, so this output is explicitly a lyric narrative
graph rather than a verified real-world knowledge base. Every relation retains
evidence text so awkward parser interpretations remain auditable.

## Browser Portfolio Export

`export_stanlyric_web.py` packages the corpus and BM25 structures into a static
JSON artifact. A portfolio page can fetch that file and run lyric-fragment search
entirely in the browser, with no search server.

Export the recommended metadata-only version:

```bash
python -m scripts.export_stanlyric_web \
  --corpus data/processed/corpus.parquet \
  --output data/processed/stanlyric_web_index.json
```

The exporter makes the content mode explicit in the final filename:

- `stanlyric_web_index_without_lyrics.json` is the default.
- `stanlyric_web_index_with_lyrics.json` is produced with
  `--include-full-lyrics`.

To generate the local full-lyrics version:

```bash
python -m scripts.export_stanlyric_web \
  --corpus data/processed/corpus.parquet \
  --output data/processed/stanlyric_web_index.json \
  --include-full-lyrics
```

### GitHub Pages Integration

The portfolio can keep its page, styling, search code, and exported data separated:

```text
your-github-io/
|-- _projects/stanlyric.md
`-- assets/
    |-- css/stanlyric/stanlyric.css
    |-- js/stanlyric/stanlyric.js
    `-- json/stanlyric/
        |-- stanlyric_web_index_without_lyrics.json
        `-- stanlyric_eval_metrics.json          # optional
```

Export directly into the portfolio repository:

```bash
python -m scripts.export_stanlyric_web \
  --corpus data/processed/corpus.parquet \
  --output /path/to/your-github-io/assets/json/stanlyric/stanlyric_web_index.json \
  --metrics outputs/evaluation/metrics.csv \
  --metrics-output /path/to/your-github-io/assets/json/stanlyric/stanlyric_eval_metrics.json
```

The metrics arguments are optional, and the exporter accepts metrics stored as
CSV, JSON, or Parquet. The portfolio JavaScript must fetch the explicit generated
filename, normally:

```text
assets/json/stanlyric/stanlyric_web_index_without_lyrics.json
```

The browser UI can use the artifact to show the top candidate, ranked result
cards, BM25 scores, relative confidence, corpus percentile, first-to-second score
gap, matched and missing terms, per-term BM25 contributions, a score chart, and
optional offline metrics. Snippets and collapsible lyrics require the
`with_lyrics` artifact.

For a Jekyll portfolio, verify the integration locally:

```bash
bundle exec jekyll serve
```

Then open `/projects/stanlyric/`. A small synthetic fallback artifact can be useful
during portfolio development, but it is optional and separate from StanLyric's
generated data.

## Export Modes

Use the `without_lyrics` artifact for a compact public portfolio: it contains the
search structures and essential result metadata, but not lyric text. Use the
`with_lyrics` artifact for local or private development when snippets and full
lyrics are needed.

The source dataset is the
[Lyrics-MIDI-Dataset](https://huggingface.co/datasets/asigalov61/Lyrics-MIDI-Dataset),
listed as CC BY-NC-SA 4.0. Review dataset and lyric redistribution terms before
publishing generated artifacts.

## Planned Improvements

- Character n-gram TF-IDF for typo-heavy or misremembered fragments.
- Dense sentence-transformer retrieval using available embeddings.
- LSA cosine similarity for explainable content-based song recommendations.
- Topic labels, artist-level profiles, and compact browser topic badges.
- Interactive filtering and visualization of OpenIE narrative subgraphs.
- BM25 and dense hybrid reranking.
- A Spotify bridge for lyric-aware recommendations beyond an existing playlist.
