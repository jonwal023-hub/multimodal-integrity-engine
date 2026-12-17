"""
detector.py

The three integrity signals:
  - peer similarity      : chunk-vs-chunk cosine similarity against every other
                           submission in the batch (self-matches excluded)
  - external similarity  : same idea, against a local reference corpus
                           (stand-in for a web search)
  - AI-content estimate  : perplexity + burstiness heuristic using distilgpt2
"""

import logging
import math
import re

import numpy as np

from indexer import split_sentences

logger = logging.getLogger(__name__)

MATCH_THRESHOLD = 0.80          # cosine similarity needed to call two chunks a match
MAX_MATCHES_PER_FILE = 3        # passages shown in the report per matched file


def jaccard(text_a, text_b):
    """Word-set overlap. Low Jaccard + high cosine = paraphrase."""
    words_a = set(re.findall(r"[a-z0-9]+", text_a.lower()))
    words_b = set(re.findall(r"[a-z0-9]+", text_b.lower()))
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)


def coverage_percentage(doc, matched_chunks):
    """Share of the document's words (after boilerplate removal) that sit in a
    sentence belonging to at least one matched chunk."""
    total = sum(s["n_words"] for s in doc["sentences"])
    if total == 0:
        return 0.0
    covered_ids = set()
    for chunk in matched_chunks:
        covered_ids.update(chunk["sentence_ids"])
    covered = sum(doc["sentences"][i]["n_words"] for i in covered_ids)
    return round(100.0 * covered / total, 1)


def _pick_top_matches(candidates):
    """candidates: list of (score, query_chunk, matched_chunk) for one matched
    file. Keep the best few. Windows overlap (stride of one sentence), so we
    skip a candidate if it shares a sentence with one already picked;
    otherwise the report would show the same passage three times."""
    candidates.sort(key=lambda c: c[0], reverse=True)
    picked, used_sentences = [], set()
    for score, q_chunk, m_chunk in candidates:
        if used_sentences & set(q_chunk["sentence_ids"]):
            continue
        picked.append((score, q_chunk, m_chunk))
        used_sentences.update(q_chunk["sentence_ids"])
        if len(picked) == MAX_MATCHES_PER_FILE:
            break
    return picked


# ---------------------------------------------------------------- peer similarity

def find_peer_matches(documents, doc_chunks, chunk_vectors, peer_index,
                      threshold=MATCH_THRESHOLD):
    """For each document, search all of its chunks against the shared index of
    every chunk in the batch.

    Returns:
        results[doc_id] = {"percentage": float,
                           "matches": {other_doc_id: [(score, q_chunk, m_chunk), ...]}}
        pair_max[(doc_a, doc_b)] = highest chunk similarity between the two docs
    """
    results = {}
    pair_max = {}
    k = peer_index.index.ntotal  # exhaustive search; fine at this corpus size

    for doc in documents:
        doc_id = doc["document_id"]
        chunks = doc_chunks[doc_id]
        results[doc_id] = {"percentage": 0.0, "matches": {}}
        if not chunks:
            continue

        scores, ids = peer_index.search(chunk_vectors[doc_id], k)
        matched_query_chunks = []
        per_file = {}

        for q_pos, q_chunk in enumerate(chunks):
            for score, idx in zip(scores[q_pos], ids[q_pos]):
                if idx < 0:
                    continue
                m_chunk = peer_index.chunks[idx]
                other_id = m_chunk["document_id"]

                # Self-match masking: a chunk always matches itself (and its
                # overlapping neighbours) at ~1.0, so skip the query's own file.
                if other_id == doc_id:
                    continue

                score = float(score)
                pair = tuple(sorted((doc_id, other_id)))
                pair_max[pair] = max(pair_max.get(pair, 0.0), score)

                if score >= threshold:
                    per_file.setdefault(other_id, []).append((score, q_chunk, m_chunk))
                    matched_query_chunks.append(q_chunk)

        results[doc_id]["percentage"] = coverage_percentage(doc, matched_query_chunks)
        results[doc_id]["matches"] = {other: _pick_top_matches(cands)
                                      for other, cands in per_file.items()}
    return results, pair_max


# ---------------------------------------------------------------- external similarity

def find_external_matches(documents, doc_chunks, chunk_vectors, ref_index,
                          threshold=MATCH_THRESHOLD):
    results = {}
    k = min(10, ref_index.index.ntotal)  # only the closest few reference chunks matter

    for doc in documents:
        doc_id = doc["document_id"]
        chunks = doc_chunks[doc_id]
        results[doc_id] = {"percentage": 0.0, "matches": {}}
        if not chunks or k == 0:
            continue

        scores, ids = ref_index.search(chunk_vectors[doc_id], k)
        matched_query_chunks = []
        per_source = {}
        for q_pos, q_chunk in enumerate(chunks):
            for score, idx in zip(scores[q_pos], ids[q_pos]):
                if idx < 0 or score < threshold:
                    continue
                m_chunk = ref_index.chunks[idx]
                per_source.setdefault(m_chunk["document_id"], []).append(
                    (float(score), q_chunk, m_chunk))
                matched_query_chunks.append(q_chunk)

        results[doc_id]["percentage"] = coverage_percentage(doc, matched_query_chunks)
        results[doc_id]["matches"] = {src: _pick_top_matches(cands)
                                      for src, cands in per_source.items()}
    return results


# ---------------------------------------------------------------- AI-content estimate

class AIDetector:
    """Perplexity + burstiness heuristic.

    Idea: a language model finds LLM-written text very predictable (low
    perplexity), and LLM sentences are uniformly predictable (low variation
    between sentences, "low burstiness"). Human writing is usually less
    predictable and more uneven.

    We score each sentence separately with distilgpt2, then combine:
        z = (LOG_PPL_PIVOT - mean_log_ppl) / LOG_PPL_SCALE
          + (BURST_PIVOT   - burstiness)   / BURST_SCALE
        probability = sigmoid(z)

    The pivots are round numbers set after looking at the scores on the
    sample data (sentences scored one at a time give perplexities of roughly
    100-350 with distilgpt2). They are NOT calibrated on a real labelled set,
    see EVALUATION.md. Treat the output as an indicator, not proof.
    """

    LOG_PPL_PIVOT = math.log(150)  # perplexity 150
    LOG_PPL_SCALE = 0.25
    BURST_PIVOT = 0.55             # std of per-sentence log-perplexity
    BURST_SCALE = 0.15
    MIN_SENTENCES = 5

    def __init__(self, model_name="distilbert/distilgpt2"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        logger.info("Loading AI-detection language model %s", model_name)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.eval()

    def sentence_log_perplexity(self, sentence):
        ids = self.tokenizer(sentence, return_tensors="pt").input_ids[:, :256]
        if ids.shape[1] < 5:
            return None
        with self.torch.no_grad():
            # .loss is the mean negative log-likelihood per token,
            # which is exactly log(perplexity)
            loss = self.model(ids, labels=ids).loss
        return float(loss)

    def score(self, text):
        sentences = [s for s in split_sentences(text) if len(s.split()) >= 6]
        log_ppls = []
        for sent in sentences:
            value = self.sentence_log_perplexity(sent)
            if value is not None:
                log_ppls.append(value)

        if len(log_ppls) < self.MIN_SENTENCES:
            return {"probability": None, "mean_perplexity": None, "burstiness": None,
                    "sentences_scored": len(log_ppls),
                    "note": "not enough text to estimate"}

        mean_log_ppl = float(np.mean(log_ppls))
        burstiness = float(np.std(log_ppls))
        z = ((self.LOG_PPL_PIVOT - mean_log_ppl) / self.LOG_PPL_SCALE
             + (self.BURST_PIVOT - burstiness) / self.BURST_SCALE)
        probability = 1.0 / (1.0 + math.exp(-z))

        return {"probability": round(100.0 * probability, 1),
                "mean_perplexity": round(math.exp(mean_log_ppl), 1),
                "burstiness": round(burstiness, 3),
                "sentences_scored": len(log_ppls),
                "note": ""}


# ---------------------------------------------------------------- risk level

def risk_level(peer_pct, external_pct, ai_prob):
    """Turn the three scores into LOW / MEDIUM / HIGH.
    The AI estimate alone can only raise risk to MEDIUM, because heuristic
    detectors are not reliable enough to justify a penalty on their own."""
    content = max(peer_pct, external_pct)
    ai = ai_prob or 0.0

    if content >= 40 or (content >= 15 and ai >= 80):
        return "HIGH"
    if content >= 15 or ai >= 80:
        return "MEDIUM"
    return "LOW"
