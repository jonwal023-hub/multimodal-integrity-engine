# Evaluation

All numbers come from `python evaluate.py --reports_dir ./reports --baseline_dir
./reports_no_filter`. The full output is in `reports/evaluation_results.md`. The
baseline folder is a second run with `--keep_boilerplate --skip_ai`.

**Read this first:** the dataset is 15 synthetic files that I built, and I chose the
thresholds after seeing how they behaved on these files. The numbers show the
pipeline does what it was designed to do on known cases. They are not an estimate
of accuracy on real student submissions.

## Dataset

15 files: 6 PDF, 5 DOCX and 4 MP4. The relationships are described in
`sample_submissions/dataset_manifest.json`.

| Relationship | Files |
|---|---|
| Exact copy (120-word paragraph) | submission_03.pdf ↔ submission_04.docx |
| Cross-modal (video reads a PDF paragraph aloud) | pitch_05.mp4 ↔ submission_06.pdf, page 2 |
| Paraphrase (every sentence reworded) | submission_07.docx ↔ submission_08.docx |
| Copied from reference text | submission_10.docx ← lithium_ion_battery_degradation.txt |
| AI-generated | submission_09.pdf |
| Original, contains the shared 147-word case prompt | submission_01, submission_02, submission_14 |
| Original, no prompt | pitch_13.mp4 |
| Broken | submission_11.pdf (0 bytes), pitch_12.mp4 (silent audio), pitch_15.mp4 (no audio stream) |

Eight files start with the same case prompt. submission_14 pastes a slightly edited
version and also has a running header/footer and a table. The videos use espeak-ng
text-to-speech (27–29 s each).

## Results by scenario

### Scenario 3: corrupted and empty files

15/15 files ended in the expected state and the run finished without errors. Logged reasons:

| File | Reason |
|---|---|
| submission_11.pdf | file is empty (0 bytes) |
| pitch_12.mp4 | audio track is silent (RMS=0.00000) |
| pitch_15.mp4 | video has no audio track |

I also ran a separate check with random bytes saved as `.pdf`, `.docx` and `.mp4`, an
unsupported `.txt`, and a DOCX that contains only the case prompt. The three
random-byte files got `UNSCORED` reports, the `.txt` was skipped with a warning, and
the prompt-only DOCX was reported as "only 4 words are left after removing 143
words of shared case-prompt text".

### Scenarios 1, 2, 5: pair detection

Unit: an unordered pair of readable files. 12 readable files give 66 pairs. Threshold: cosine ≥ 0.80.

| | Predicted copy | Predicted not copy |
|---|---|---|
| **Actual copy** | TP = 3 | FN = 0 |
| **Actual not copy** | FP = 0 | TN = 63 |

Precision 1.00, Recall 1.00.

| Pair | Type | Best cosine | Word overlap (Jaccard) |
|---|---|---|---|
| submission_03 / submission_04 | exact copy | 1.000 | 1.00 |
| pitch_05 / submission_06 | cross-modal | 0.857 | 0.66 |
| submission_07 / submission_08 | paraphrase | 0.812 | 0.21 |

The paraphrase pair is the Scenario 2 case: meaning is close (0.81) while
word overlap is low (0.21), so exact string matching would miss it. The
cross-modal match in `reports/pitch_05.mp4.md` points to `00:00:05 - 00:00:28` of
the video and page 2 of the PDF.

### Threshold sweep

The lowest true pair scored 0.812, and the highest pair that is not a copy scored 0.741.

| Threshold | TP | FP | FN | Precision | Recall |
|---|---|---|---|---|---|
| 0.60 | 3 | 30 | 0 | 0.09 | 1.00 |
| 0.70 | 3 | 10 | 0 | 0.23 | 1.00 |
| 0.75 | 3 | 0 | 0 | 1.00 | 1.00 |
| **0.80** | 3 | 0 | 0 | 1.00 | 1.00 |
| 0.85 | 2 | 0 | 1 | 1.00 | 0.67 |
| 0.90 | 1 | 0 | 2 | 1.00 | 0.33 |

Any threshold from 0.75 to 0.80 separates the classes on this data. The gap is only
about 0.07 wide, though. All files discuss the same company and case, so unrelated
submissions already score around 0.6–0.74 against each other.

### Document level (Scenario 5)

A document is flagged when its peer or external similarity is ≥ 15% (the MEDIUM cut-off).

| | Flagged | Not flagged |
|---|---|---|
| **Contains copied content** | TP = 7 | FN = 0 |
| **Original** | FP = 0 | TN = 5 |

Both files in each pair count as positive, because the system cannot tell which one
copied. The batch summary with the full similarity matrix is in `reports/summary.md`.

### External matching

submission_10.docx was matched to `lithium_ion_battery_degradation.txt`, with 85% of
its text flagged. No other file had external matches.

### Scenario 4: boilerplate

| Original file with the case prompt | Peer % with filter | Peer % without filter |
|---|---|---|
| submission_01.pdf | 0.0 | 37.9 |
| submission_02.docx | 0.0 | 42.6 |
| submission_14.pdf | 0.0 | 40.4 |

Without the filter, the run produces **26 false-positive pairs**; with it, 0. The
filter removed 143 of the 147 prompt words from each file. The remaining 4 words
form one short sentence ("Clearly state your assumptions."), which is below the
6-word minimum. In submission_14 the filter removed 118 words. The edited
sentence survived (see failure 4).

### AI-content indicator

Flag = probability ≥ 80%. The two videos have fewer than 5 scorable sentences, so they were skipped.

| | Flagged | Not flagged |
|---|---|---|
| **AI-generated** | TP = 1 | FN = 0 |
| **Not labelled AI** | FP = 1 | TN = 8 |

Precision 0.50, Recall 1.00.

| File | Probability | Mean perplexity | Burstiness |
|---|---|---|---|
| submission_09 (AI) | 90.6 | 109.0 | 0.40 |
| submission_08 | **86.2** | 134.6 | 0.34 |
| submission_07 | 37.1 | 145.5 | 0.65 |
| others | 0.2 – 20.8 | 198 – 353 | 0.52 – 0.98 |

There is only one positive example, so these numbers say very little. See failure 1.

## Chunk size experiment

My first version used back-to-back chunks of about 70 words with a one-sentence
overlap. With that setup the cross-modal pair scored only 0.62 and was missed. I
compared settings with `experiments/chunk_size_sweep.py`:

| Window (words) | Stride | True pairs (paraphrase, cross-modal, copy) | Best false pair |
|---|---|---|---|
| 30 | back-to-back | 0.802, 0.904, 1.0 | 0.750 |
| 30 | 1 sentence | 0.802, 0.972, 1.0 | 0.750 |
| 40 | back-to-back | 0.726, 0.812, 1.0 | 0.730 |
| **40** | **1 sentence** | **0.812, 0.857, 1.0** | **0.741** |
| 50 | 1 sentence | 0.812, 0.819, 1.0 | 0.759 |
| 70 | back-to-back | 0.625, 0.831, 1.0 | 0.734 |
| 70 | 1 sentence | 0.800, 0.831, 1.0 | 0.739 |

With back-to-back chunks, a copied passage is split across two chunks and each half
is mixed with other text. Starting a window at every sentence fixes this. 40 words
gave the largest gap between the weakest true pair and the strongest false pair.
The cost is about one vector per sentence instead of one per 2–3 sentences.

## Failure analysis

### 1. AI false positive on submission_08 (86%)

submission_08 is a careful paraphrase written in smooth, formal English. Its
perplexity (135) and burstiness (0.34) are close to the real AI file. Two
honest points:
- When I built the dataset, all texts were written with an AI assistant: the
  "human" files in a deliberately informal student style, submission_09 in default
  LLM style. submission_08 is in effect AI-reworded text. The label "not AI"
  describes the scenario I intended, not how the text was actually produced, so
  the ground truth for this signal is weak.
- The pivots (perplexity 150, burstiness 0.55) were set after looking at these
  scores, with one positive example. That is overfitting by construction.

How I would fix it: calibrate on a real labelled set, for example earlier
competition submissions from before 2022 plus LLM rewrites of the same prompts.
Report a score band instead of a single number, and compare against a trained
detector or a two-model method such as Binoculars. The current safeguard stays:
the AI score alone can only raise a file to MEDIUM.

### 2. The paraphrase pair barely passes, and its coverage is understated

The paraphrase pair scored 0.812, only 0.012 above the threshold, and the paired
files show 36% and 38% similarity even though submission_08 rewrites *every*
sentence of submission_07. Comparing paragraph by paragraph with the same model,
the five reworded paragraphs score 0.64–0.80. Most fall below 0.80 on their own.
MiniLM only gets above the line when two neighbouring reworded sentences line up
in the same window. A slightly harder paraphrase, or a threshold of 0.85, would
miss this pair completely.

How I would fix it:
- Add a "review" band (0.70–0.80) where candidates are re-scored with a
  cross-encoder (for example `cross-encoder/stsb-roberta-base`) or a larger
  embedding model.
- Compute coverage by aligning sentences inside matched windows, so it does not
  depend on window boundaries.
- Re-tune thresholds on a real paraphrase set.

### 3. ASR errors in transcripts

Whisper-base made several errors on the synthetic voice: "capping the charge" →
"camping the charge", "VoltRide could extend" → "Volt ride could and", "every
night" → "and redight". In pitch_13 it turned "pitch" into "bitch". The cross-modal
match still worked (0.857), because sentence embeddings tolerate word-level
errors, but word overlap fell to 0.66. The passage quoted in the report also
contains the errors. espeak-ng is a clean, slow American voice; real pitches with
accents, background noise and fast speech will be worse.

How I would fix it:
- Use whisper-small or medium, through faster-whisper, to keep the cost down.
- Pass the case prompt vocabulary (company name, city names) as Whisper's
  `initial_prompt`.
- Keep the timestamps prominent so the reviewer can listen to the clip, and show
  an ASR confidence value next to each transcript passage.

### 4. Boilerplate rule: gaps in both directions (risk, partly observed)

- The edited copy of the case prompt in submission_14 ("1500 words, analyze") is
  not an exact sentence match, so about 25 words of the prompt stayed in the file.
  It caused no false match here only because the other files' prompt sentences
  had already been removed. A template that appears in several slightly
  different versions would get through.
- In the other direction: if three or more students copy the same paragraph,
  for example from a group chat or one online article, it meets the "3+ files"
  rule and gets deleted as boilerplate. I did not include such a case in the
  dataset, but the logic clearly allows it.

How I would fix it:
- Let organisers upload the official prompt and remove only text that matches it,
  using fuzzy matching (MinHash on word shingles) so small edits are still
  caught.
- Base the threshold on a share of the batch (for example 1% of 10,000 files)
  instead of a fixed 3.
- List removed sentences in the report, with how many files contained each one,
  so a reviewer can spot a copying ring.

## Trade-offs

**Embedding model: all-MiniLM-L6-v2.** 22M parameters, 384 dimensions, fast on
CPU. The whole 15-file run, including Whisper and the AI scoring, takes about 28
seconds on 2 CPU cores. A larger model such as all-mpnet-base-v2 (768
dimensions) would probably separate paraphrases better (failure 2). It would cost
several times the encoding time and twice the index memory, which at 1M chunks means
about 3 GB instead of 1.5 GB of float32 vectors. For a first-pass filter, MiniLM is
the better cost/quality point, and harder cases can go to a re-ranker.

**Index: FAISS IndexFlatIP.** Exact search, no training step, and results are
easy to explain. With about 100 chunks, approximate search gives no benefit. Flat
search time grows linearly with the index size, so for about 1M chunks I would
switch to HNSW (see README). The other option, a plain NumPy similarity matrix,
works at this size too. I used FAISS so the code path stays the same when the
index type changes.

**ASR: whisper-base (74M).** whisper-tiny is about twice as fast but makes more
errors on numbers and names, which matter for matching. small/medium are more
accurate but much slower on CPU. Base handled 28-second clips in a few seconds each.

**AI detection: perplexity heuristic with distilgpt2.** I chose it because every
number can be explained (perplexity, standard deviation, a logistic function) and
the model is small. Fine-tuned classifiers such as the RoBERTa GPT-2 output
detector were trained on older model outputs, and I would expect them to transfer
poorly to current LLM text. They are also harder to explain to a reviewer. Both
approaches are unreliable on short texts, which is why the score is labelled an
indicator and cannot produce HIGH risk on its own.
