# Multimodal Submission Integrity & Plagiarism Detection Engine

A CLI pipeline that reads PDF, DOCX and MP4 submissions, turns them into text
(MP4 via Whisper speech-to-text), and checks every submission for:

- **Peer similarity**: overlap with other submissions in the same batch, including
  video-to-document matches
- **External similarity**: overlap with a local reference corpus (stand-in for web search)
- **AI-content likelihood**: a perplexity + burstiness heuristic

Every flag links to the exact passages on both sides, with page numbers or video
timestamps, so a reviewer can check it quickly.

## Quick start

```bash
# system tools: ffmpeg is required; espeak-ng only to regenerate the sample videos
sudo apt install ffmpeg espeak-ng        # macOS: brew install ffmpeg espeak-ng

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# run the pipeline on the sample data (single command)
python run_integrity_check.py --input_dir ./sample_submissions --output_dir ./reports

# score the reports against the ground truth
python evaluate.py --reports_dir ./reports
```

The first run downloads three models from the Hugging Face hub (about 700 MB in
total): `all-MiniLM-L6-v2`, `openai/whisper-base` and `distilgpt2`. After that, the
15-file sample takes about 30 seconds on a 2-core CPU.

The sample data is already committed. To rebuild it: `python generate_sample_data.py`.

### Options

| Flag | Default | Meaning |
|---|---|---|
| `--reference_dir` | `./reference_corpus` | texts used for the external score |
| `--threshold` | `0.80` | cosine similarity needed for a chunk match |
| `--boilerplate_min_docs` | `3` | a sentence in this many files counts as boilerplate |
| `--keep_boilerplate` | off | turn the boilerplate filter off (used for the comparison in EVALUATION.md) |
| `--whisper_model` | `openai/whisper-base` | any Whisper checkpoint on the HF hub |
| `--skip_ai` | off | skip the AI-content estimate |

## Project layout

```
extractors.py            PDF / DOCX / MP4 -> text segments with page or timestamp
indexer.py               sentences, boilerplate filter, chunking, embeddings, FAISS index
detector.py              peer + external matching, AI heuristic, risk level
reporter.py              per-file JSON + Markdown reports, batch summary
run_integrity_check.py   CLI entry point
evaluate.py              precision / recall / confusion matrices vs the manifest
generate_sample_data.py  builds sample_submissions/ and reference_corpus/
experiments/chunk_size_sweep.py   experiment behind the chunk size choice
sample_submissions/      15 test files + dataset_manifest.json (ground truth)
reference_corpus/        3 reference texts for the external check
reports/                 output of the last run (committed so you can read it)
```

## How it works

1. **Extract.** PDFs are read page by page with PyMuPDF. Lines that repeat at the
   top or bottom of most pages (running headers, "Page 2 of 3") are dropped. DOCX
   files are read with python-docx; DOCX has no fixed pages, so the page number
   counts explicit page breaks. For MP4, `ffprobe` checks for an audio stream,
   `ffmpeg` decodes it to 16 kHz mono, and Whisper transcribes it with
   timestamps. Empty files, unreadable files, videos without audio and silent
   audio raise an `ExtractionError`. The file is logged, gets an `UNSCORED`
   report, and the batch continues.
2. **Sentences.** Text is split into sentences, and each sentence keeps its page or
   time range. Whisper segments often end mid-sentence, so the transcript is joined
   first and each sentence gets the time span of the segments it touches.
3. **Boilerplate filter.** A sentence (6+ words, compared after lowercasing and
   stripping punctuation) that appears in 3 or more submissions is treated as shared
   template text and removed before scoring. This is what keeps the 147-word case
   prompt, pasted into 8 of the files, from making everyone look like a copier.
4. **Chunks.** A window starts at every sentence and grows to about 40 words
   (stride of one sentence). See EVALUATION.md for why the window is this small.
5. **Embeddings + index.** Each chunk is embedded with `all-MiniLM-L6-v2`
   (384-dim, L2-normalised, so dot product = cosine similarity) and added to a FAISS
   `IndexFlatIP` (exact search). The reference corpus gets its own index.
6. **Peer matching.** Every chunk of a document is searched against the whole index.
   Results from the same document are skipped (self-match masking). A chunk pair
   with cosine ≥ 0.80 is a match.
   `peer_similarity_percentage` = words in matched sentences ÷ words scored × 100.
7. **External matching.** Same as above, against the reference index.
8. **AI heuristic.** Each sentence is scored with distilgpt2. Mean log-perplexity
   (how predictable the text is) and its standard deviation across sentences
   ("burstiness") go through a logistic function. It needs at least 5 sentences.
9. **Risk level.**
   - HIGH: peer or external ≥ 40%, or ≥ 15% together with AI ≥ 80%
   - MEDIUM: peer or external ≥ 15%, or AI ≥ 80% on its own
   - LOW: everything else
   - UNSCORED: the file could not be read

   The AI estimate alone never gives HIGH.

## Output

For each file `X`, the run writes `reports/X.json` and `reports/X.md`. It also writes
`reports/summary.json`, `reports/summary.md` (a table of all files plus a file-to-file
similarity matrix) and `reports/run.log`.

The JSON follows the schema in the brief (`document_id`, `total_integrity_risk`,
`scores`, `peer_matches`, `multimodal_matches`, `explanations`). It adds three
extra fields:

- `lexical_overlap` in every match: word-set Jaccard. A high cosine with a low
  Jaccard points to paraphrasing.
- `external_matches`: the same structure as `peer_matches`, for reference-corpus hits.
  The brief asks for passages for every overlap, and the example schema has no
  place for these.
- `processing`: status, error message, words scored, boilerplate words removed,
  and the raw AI heuristic values.

A match is placed in `multimodal_matches` when one side is a video transcript and the
other is a document. PDF-vs-DOCX matches go in `peer_matches`.

## Assumptions

- **Chunk size.** The brief suggests 200–400 tokens. I use about 40 words (around
  55 tokens) because a 20–30 second clip is only 60–80 words, and in larger
  chunks the copied part gets diluted by unrelated text. The experiment is in
  EVALUATION.md.
- **Boilerplate = 3+ files.** Real copying usually involves 2 files; template text
  shows up in many. The downside is covered in the failure analysis.
- **DOCX pages** come from explicit page breaks, since Word decides the real
  layout when it renders the document.
- **External search** is simulated with a local folder of reference texts, which the
  brief allows. The three texts were written for this project in an encyclopedia
  style; they are not copied from Wikipedia.
- **Whisper** runs through Hugging Face `transformers`, not the `openai-whisper`
  package. The weights are the same OpenAI checkpoints, the pipeline returns
  segment timestamps directly, and `transformers` is already needed for
  distilgpt2.
- **Silence** means an RMS level below 0.001. The check runs before Whisper
  because Whisper often invents text ("Thank you.") for silent audio.
- **Direction of copying** can't be inferred from text alone: both files in a matched
  pair get flagged, and the report says to check submission times.
- **AI heuristic constants** (perplexity 150, burstiness 0.55) are round numbers I set
  after looking at the scores on this dataset. They have not been calibrated on real
  student writing.

## Scaling to 10,000 submissions

**Workload assumptions.** 10,000 submissions per challenge: about 60% PDF/DOCX of
around 2,000 words, and 40% videos of about 3 minutes. That gives about 200 hours
of audio. With one window per sentence, it comes to roughly 100 chunks per document,
or about 1 million vectors.

**Architecture.**

```
upload -> object storage (S3/GCS) -> queue (SQS / RabbitMQ / Redis+Celery)
   |-> CPU workers: PDF/DOCX extraction, sentence split, sentence hashing
   |-> GPU workers: Whisper ASR (batched), then embeddings + AI scoring (batched)
   -> Postgres (documents, sentences, chunk metadata, sentence-hash counts)
   -> vector DB (chunk vectors)  -> matching workers -> report writer
```

- Each stage is a separate queue with its own worker pool, so slow video
  transcription never blocks text documents. A failed job goes to a dead-letter
  queue with the error, which is the same idea as `UNSCORED` here.
- **Compute.** ASR is the largest cost. Whisper on a GPU, preferably through
  faster-whisper/CTranslate2 with int8 and batching, runs many times faster than
  real time. 200 hours of audio becomes a few GPU-hours, spread over a small pool
  of T4/L4-class GPUs. Text extraction is cheap and runs on CPU. MiniLM
  embeddings for 1M chunks take minutes on one GPU, and are also acceptable on a
  CPU pool. The distilgpt2 AI scoring should be batched (it currently scores one
  sentence at a time) or replaced with a single pass over the full text.
- **Boilerplate at scale.** Sentence hashes go into a table of `hash -> number of
  submissions`, updated as each file arrives. A sentence counts as boilerplate when
  the count passes a percentage of the batch, for example 1%. If organisers upload
  the official case prompt, it is removed directly.
- **Vector index.** At 1M × 384 float32 vectors (about 1.5 GB), an exact Flat
  index is still possible on a GPU. On CPU, all-vs-all comparison is about 10¹²
  dot products, which is too slow, so I would use **HNSW** (FAISS `IndexHNSWFlat`,
  or a managed store such as Qdrant/Milvus/pgvector with HNSW). It answers top-k
  queries in about 1 ms with high recall. Each chunk asks for its top 20
  neighbours, and those candidates are re-scored with exact cosine before
  thresholding. If memory becomes the limit, IVF-PQ compresses the vectors at
  some cost to recall. Flat stays the right choice under about 100k vectors,
  which covers this prototype.
- **Cheap first pass for exact copies.** MinHash/LSH on word shingles catches
  verbatim copies at very low cost, so the embedding step only has to find
  paraphrases and cross-modal matches.
- **Two matching phases.** (1) An incremental phase: each new submission is
  queried as soon as it is indexed, so reviewers get early flags within minutes.
  (2) A final pass after the deadline re-runs matching against the complete
  index, because the earliest submitters had nothing to match against when they
  arrived.
- **Bottlenecks.**
  - Throughput: ASR, then nearest-neighbour search, then AI scoring.
  - Latency per submission: queue wait plus ASR for videos (tens of seconds on
    GPU) and under a second of search.
  - Cost: GPU hours for ASR, plus vector DB memory. Running GPUs only during the
    submission window (autoscaling to zero) is the main way to save money.
- **Reports** are written to object storage and linked from the reviewer dashboard.
  The JSON schema stays the same.

## Known limitations

- Similarity thresholds were chosen on a 15-file synthetic set, so the scores in
  EVALUATION.md are optimistic.
- The AI heuristic gave one false positive on this data. It is an indicator only.
- The peer percentage counts whole sentences inside matched windows, so it can
  overstate or understate the real overlap by a sentence or two.
- Scanned (image-only) PDFs are reported as unreadable. OCR is not included.

## Use of AI coding assistants

As the brief requires, here is how I used AI tools. I used Claude (Anthropic) as a
coding assistant for much more than boilerplate. It drafted most of the Python
modules, the evaluation script and the documentation. It also wrote all the
synthetic submission and reference texts, including `submission_09.pdf`, which is
meant to be AI-written. _[Describe your own part here accurately: for example
which design decisions you made, what you ran, tested, debugged and changed
yourself.]_
