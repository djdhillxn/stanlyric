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
- Builds resumable Cohere Embed v4 dense song embeddings for clustering,
  semantic exploration, and recommendation experiments.
- Builds sparse embedding kNN graphs and weighted Leiden song communities.
- Projects the full embedding corpus with reproducible 3D UMAP, evaluates it
  against a PCA baseline, and exports a compact Three.js portfolio atlas.
- Explains embedding communities with binary-incidence c-TF-IDF, contrastive
  prevalence, graph boundaries, embedding cohesion, artist diversity, and a
  bridge to the existing 40-topic NMF model.
- Builds a strict CPM Leiden hierarchy of broad Regions, middle Communities,
  and adaptively refined Neighborhoods using multiseed stability and semantic
  stopping rules.
- Builds evidence packets and optional LLM-generated titles/descriptions for
  every hierarchy node from terms, artists, representative songs, graph metrics,
  and NMF bridges.
- Extracts subject-relation-object triples with Stanford OpenIE and builds
  heterogeneous artist-song-phrase narrative graphs.
- Exports a static JSON index that runs entirely in the browser.
- Supports public metadata-only and local full-lyrics export modes.

## Repository Layout

```text
stanlyric/
|-- assets/
|   `-- json/stanlyric/             # portfolio-ready web index copies
|-- apps/
|   `-- openie_explorer/            # local-only narrative graph browser app
|-- data/
|   |-- raw/                        # downloaded source data
|   |-- processed/
|   |   |-- corpus.parquet
|   |   |-- stanlyric_bm25.pkl
|   |   |-- cohere_embeddings/          # generated dense embeddings, Git-ignored
|   |   |-- stanlyric_web_index_without_lyrics.json
|   |   `-- stanlyric_web_index_with_lyrics.json
|   `-- sample_lyrics.csv           # tiny smoke-test corpus
|-- notebooks/
|   |-- 01_bm25_song_identifier.ipynb
|   |-- 02_nmf_topic_modeling.ipynb
|   |-- 03_nmf_topic_exploration.ipynb
|   |-- 04_openie_narrative_graph.ipynb
|   |-- 05_full_openie_colab.ipynb
|   |-- 06_cohere_song_embeddings.ipynb
|   |-- 07_embedding_leiden_communities.ipynb
|   `-- 08_openie_graph_explorer.ipynb
|-- java/
|   `-- StanLyricOpenIE.java         # small CoreNLP API bridge
|-- outputs/
|   |-- evaluation/                 # retrieval evaluation tables and plots
|   |-- topic_modeling/             # NMF models, metrics, topics, and profiles
|   |-- topic_analysis/             # topic, song, and artist exploration tables
|   |-- embedding_communities/      # Leiden, atlas, and interpretation artifacts
|   |-- hierarchical_communities/   # CPM sweeps, hierarchy, and explanations
|   |-- openie_graph/               # triples and graph interchange artifacts
|   `-- openie_explorer_index/      # optional local search summaries, Git-ignored
|-- scripts/
|   |-- discover_hf_files.py
|   |-- download_data.py
|   |-- prepare_corpus.py
|   |-- build_index.py
|   |-- search.py
|   |-- evaluate.py
|   |-- train_nmf_topics.py
|   |-- embed_songs_cohere.py
|   |-- build_embedding_communities.py
|   |-- build_embedding_atlas.py
|   |-- analyze_embedding_communities.py
|   |-- build_hierarchical_communities.py
|   |-- label_hierarchy_nodes.py
|   |-- export_hierarchy_labels.py
|   |-- setup_stanford_openie.py
|   |-- build_narrative_graph.py
|   |-- build_full_narrative_graph.py
|   |-- build_openie_explorer_index.py
|   |-- serve_openie_explorer.py
|   `-- export_stanlyric_web.py
|-- src/
|   |-- bm25.py
|   |-- data.py
|   |-- evaluation.py
|   |-- hf_download.py
|   |-- search.py
|   |-- text.py
|   |-- cohere_embeddings.py
|   |-- embedding_communities.py
|   |-- embedding_atlas.py
|   |-- community_interpretability.py
|   |-- hierarchical_communities.py
|   |-- openie_graph.py
|   |-- openie_explorer.py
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
- `06_cohere_song_embeddings.ipynb` estimates and runs resumable Cohere Embed v4
  song embeddings for dense clustering and semantic analysis.
- `07_embedding_leiden_communities.ipynb` builds the embedding graph and 3D atlas,
  explains communities, and constructs the full Region → Community → Neighborhood
  hierarchy through imported functions. Its final section builds evidence packets
  and optional OpenAI prompts for hierarchy titles and descriptions.
- `08_openie_graph_explorer.ipynb` audits the full OpenIE Colab artifacts,
  previews song/entity/relation graph slices, and can launch the local Flask
  explorer through direct imports.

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

## Cohere Song Embeddings

`scripts.embed_songs_cohere` builds dense embeddings for the cleaned corpus using
Cohere's [Embed API](https://docs.cohere.com/v2/reference/embed). The default is
`embed-v4.0` with `input_type=clustering`, which Cohere documents for
unsupervised grouping tasks. The runner uses a batch size of 96, the API's
per-request text-input maximum, and throttles to 1,900 inputs per minute by
default, just below Cohere's documented 2,000 inputs/minute Embed limit. Cohere
currently documents trial keys as limited to 1,000 API calls per month; the
36,545-song corpus needs about 381 batched calls before retries. Cohere's
[rate-limit documentation](https://docs.cohere.com/docs/rate-limits) and
dashboard remain the source of truth for your key.

Install dependencies, then set a key without committing it:

```bash
python -m pip install -r requirements.txt
export COHERE_API_KEY="your_key_here"
```

Estimate the run without calling the API:

```bash
python -m scripts.embed_songs_cohere --dry-run
```

Run or resume the full cleaned corpus:

```bash
python -u -m scripts.embed_songs_cohere \
  --corpus data/processed/corpus.parquet \
  --output-dir data/processed/cohere_embeddings \
  --model embed-v4.0 \
  --input-type clustering \
  --output-dimension 1024 \
  --batch-size 96 \
  --inputs-per-minute 1900 \
  --checkpoint-batches 10
```

For Cohere trial keys, long lyric batches can hit token-per-minute limits before
request-count limits. Resume with a smaller batch and an approximate token budget:

```bash
python -u -m scripts.embed_songs_cohere \
  --corpus data/processed/corpus.parquet \
  --output-dir data/processed/cohere_embeddings \
  --model embed-v4.0 \
  --input-type clustering \
  --output-dimension 1024 \
  --batch-size 32 \
  --inputs-per-minute 600 \
  --tokens-per-minute 80000 \
  --checkpoint-batches 10 \
  --max-retries 10 \
  --retry-max-seconds 180
```

The same command resumes from completed checkpoint parts after an interruption.
Every checkpoint writes compressed part embeddings and doc metadata under
`data/processed/cohere_embeddings/`, plus request timing and retry logs. When the
run finishes, it assembles:

- `song_embeddings_float32.npy`: memory-mappable dense matrix;
- `song_embedding_index.parquet`: row-aligned song metadata;
- `manifest.json`: model, corpus fingerprint, text settings, parts, and final paths;
- `logs/request_log.jsonl`: request completions, retries, and failures.

If parts already exist and only the final matrix needs rebuilding:

```bash
python -m scripts.embed_songs_cohere \
  --output-dir data/processed/cohere_embeddings \
  --assemble-only
```

Use `notebooks/06_cohere_song_embeddings.ipynb` as the notebook control panel for
dry-run sizing, API-key setup, extraction, and artifact inspection. The generated
embedding directory is ignored by Git because it is API-derived and large.

## Embedding Communities

After the Cohere run finishes, `scripts.build_embedding_communities` turns the
dense song matrix into an interpretable graph workflow:

1. load `song_embeddings_float32.npy` and `song_embedding_index.parquet`;
2. L2-normalize embeddings and build a sparse k-nearest-neighbor graph;
3. weight edges by cosine similarity;
4. symmetrize with mutual kNN by default for cleaner neighborhoods;
5. run weighted Leiden community detection;
6. save song assignments, community summaries, and a smaller community graph.

Install the graph dependencies through the normal requirements file:

```bash
python -m pip install -r requirements.txt
```

Run the default local analysis:

```bash
python -u -m scripts.build_embedding_communities \
  --embedding-dir data/processed/cohere_embeddings \
  --output-dir outputs/embedding_communities \
  --neighbors 30 \
  --symmetrize mutual \
  --resolution 1.0 \
  --seed 42
```

If mutual kNN is too sparse, rerun with `--symmetrize union` or increase
`--neighbors`. If communities are too broad, increase `--resolution`; if they are
too fragmented, lower it.

Artifacts under `outputs/embedding_communities/` include:

- `embedding_knn_edges.parquet`: weighted song-song edge list;
- `leiden_song_communities.parquet`: one community assignment per song;
- `leiden_community_summary.csv`: sizes, internal density, top artists, and
  representative songs;
- `leiden_community_edges.parquet`: aggregated community-community graph edges;
- `leiden_community_graph.graphml`: compact graph for Gephi or browser prototypes;
- `leiden_embedding_community_config.json`: reproducible settings and metrics.

Use `notebooks/07_embedding_leiden_communities.ipynb` for a direct, function-based
full-corpus workflow. It fits reproducible 3D UMAP and PCA projections, measures
trustworthiness and neighbor overlap, runs Leiden over UMAP's weighted
high-dimensional neighborhood graph, and exports the static browser atlas.

Run the same pipeline without the notebook:

```bash
python -u -m scripts.build_embedding_atlas \
  --embedding-dir data/processed/cohere_embeddings \
  --output-dir outputs/embedding_communities \
  --neighbors 30 \
  --min-dist 0.12 \
  --resolution 1.0 \
  --seed 42
```

The original 36,545-song baseline contains 50 RBConfiguration Leiden communities
with modularity 0.5691. It remains available for comparison rather than serving
as the hierarchy's required middle layer. The 3D UMAP projection has sampled
trustworthiness 0.7534 and top-15
neighbor overlap 0.1291. The three-component PCA baseline retains 6.09% of linear
variance and has neighbor overlap 0.0484. UMAP does not define PCA-style
explained variance because it is a nonlinear projection.

Additional atlas artifacts include:

- `embedding_projection_3d.parquet`: song metadata, UMAP coordinates, and
  community assignments;
- `embedding_projection_diagnostics.json`: UMAP fidelity and PCA baseline metrics;
- `stanlyric_embedding_atlas.json`: 4.25 MiB quantized browser payload containing
  song identity, community membership, and six semantic neighbors per song.

### Community interpretation

The embedding coordinates explain where songs sit, but not why a Leiden
community hangs together. `scripts.analyze_embedding_communities` adds several
complementary explanations without treating the dense embedding dimensions as
literal words:

- binary song-incidence c-TF-IDF and distinctive unigrams/bigrams, with prevalence,
  lift, and smoothed log-odds against the complete corpus;
- representative songs nearest each centroid in the original 1,024-dimensional
  cosine space;
- embedding cohesion and a stratified cosine silhouette estimate;
- weighted internal edge strength, conductance, and boundary songs that connect
  several communities;
- artist diversity, normalized entropy, effective artist count, and dominant
  artist share;
- a bridge to the saved 40-topic NMF model through each community's average topic
  mixture and topic lift over the corpus baseline.

Each lyric term counts at most once per song, and repeated-token phrases are
excluded from labels, so repeated choruses do not dominate the explanation.
Display terms are ranked by c-TF-IDF multiplied by
`log1p(prevalence_lift - 1)` for terms with positive lift and log-odds; the raw
component scores remain in the saved table.

Run the interpretation layer independently after the Leiden and NMF artifacts
exist:

```bash
python -u -m scripts.analyze_embedding_communities
```

Complete tables are written under
`outputs/embedding_communities/interpretability/`. The compact
`stanlyric_community_insights.json` contains selected metrics, terms, NMF bridges,
representatives, and boundary songs for the static portfolio, but no lyrics or
dense embedding vectors. Notebook 07 runs the same imported functions directly
and provides a cell for inspecting any community by rank.

The current cosine silhouette estimate is slightly negative globally, while
Leiden modularity is positive. That combination is useful rather than
contradictory: the weighted graph has community structure, but many lyric
neighborhoods overlap in the original embedding space and should not be described
as clean spherical clusters.

### Hierarchical communities

`scripts.build_hierarchical_communities` replaces an arbitrary fixed community
count with a strict three-level interpretation:

- **Regions** aggregate middle communities into stable broad semantic areas;
- **Communities** are selected from a multiseed CPM resolution sweep;
- **Neighborhoods** refine only suitable Communities and never cross a parent
  boundary.

The middle sweep records adjusted Rand index (ARI), normalized variation of
information (NVI), adjacent-resolution agreement, balance, and fragmentation.
The lowest-resolution candidate within a small tolerance of the best eligible
score is selected, which favors a simpler stable partition without demanding a
particular count. Regions are found on the weighted quotient graph of those
Communities. A proposed Neighborhood split is accepted only when all children
meet the size floor and the split passes seed stability, internal-edge retention,
embedding-cohesion gain, and NMF-topic-separation gates.

Run the full experiment from the repository root:

```bash
python -u -m scripts.build_hierarchical_communities
```

The current run selects **20 Regions → 139 Communities → 175 Neighborhoods**.
Twenty-eight Communities pass the adaptive split rules; the other 111 become
terminal Neighborhoods unchanged. Region seed agreement is ARI 0.9899. Middle
agreement is more ambiguous at ARI 0.5378, so song-level assignment stability is
saved explicitly instead of presenting every middle boundary as certain.

`outputs/hierarchical_communities/` contains every candidate run and membership,
the adaptive Leiden resolution profile, selected hierarchy tables, split
diagnostics, GraphML, level-specific c-TF-IDF/NMF/representative/boundary
explanations, and `hierarchy_summary.json`. The compact
`stanlyric_hierarchy.json` is about 2.35 MiB and contains no lyrics or dense
vectors; it is reserved for the later portfolio integration. The original
50-community artifacts under `outputs/embedding_communities/` are left untouched.

### Hierarchy labels and descriptions

`scripts.label_hierarchy_nodes` turns the saved hierarchy explanations into
auditable evidence packets for LLM-assisted copywriting. The default mode is dry:
it writes node evidence and prompt previews without calling any API.

```bash
python -m scripts.label_hierarchy_nodes --preview-prompts 5
```

When ready, set an OpenAI key in the environment and generate labels top-down.
The run resumes from accepted JSONL records if interrupted.

```bash
export OPENAI_API_KEY="your_key_here"
export OPENAI_MODEL="your_preferred_model"

python -u -m scripts.label_hierarchy_nodes \
  --generate \
  --batch-size 1
```

The output under `outputs/hierarchical_communities/labeling/` includes
`node_evidence.jsonl`, prompt previews, raw responses,
`hierarchy_node_descriptions.jsonl`, a Parquet table, and a JSON payload. The
prompting layer uses derived evidence rather than full lyrics by default. The
OpenAI wrapper automatically maps the CLI's `--max-tokens` budget to
`max_completion_tokens` for GPT-5/o-series chat models and falls back for older
models when needed.

Merge the generated titles and descriptions into the compact hierarchy payload
for the portfolio:

```bash
python -m scripts.export_hierarchy_labels
```

This writes
`outputs/hierarchical_communities/labeling/stanlyric_hierarchy_labeled.json`,
where `node.label` is the generated title and the original slash-joined term
label remains available as `node.term_label`.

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

### Local OpenIE Explorer

The full OpenIE graph is intentionally local-only. After bringing the Colab
artifacts back under `stanlyric_colab/outputs/openie_graph_full/`, launch a
browser explorer that queries bounded graph slices from SQLite:

```bash
python -m scripts.stanlyric serve-openie-explorer \
  --graph-dir stanlyric_colab/outputs/openie_graph_full
```

Open `http://127.0.0.1:7861` to inspect extraction health, search songs,
entities, and relation phrases, and visualize song/entity/relation ego graphs
with evidence provenance. The app does not publish lyrics or graph data to the
portfolio; the large SQLite and Parquet files stay on disk.

For faster search and overview panels, build optional local summary tables:

```bash
python -m scripts.stanlyric build-openie-explorer-index \
  --graph-dir stanlyric_colab/outputs/openie_graph_full \
  --overwrite
```

The index is written under `outputs/openie_explorer_index/`, which is ignored by
Git. Notebook `08_openie_graph_explorer.ipynb` provides the same audit workflow
through direct imports and can launch the Flask app without subprocess command
construction.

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
- LSA cosine similarity for explainable content-based song recommendations.
- Interactive navigation across hierarchical embedding communities.
- Topic labels, artist-level profiles, and compact browser topic badges.
- Interactive filtering and visualization of OpenIE narrative subgraphs.
- BM25 and dense hybrid reranking.
- A Spotify bridge for lyric-aware recommendations beyond an existing playlist.
