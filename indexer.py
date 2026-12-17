"""
indexer.py

Everything between "raw extracted text" and "vectors in an index":
  1. split segments into sentences (keeping page / timestamp metadata)
  2. remove boilerplate sentences that appear in many submissions
     (the shared case prompt, standard instructions)
  3. group sentences into overlapping chunks
  4. embed chunks with all-MiniLM-L6-v2
  5. store them in a FAISS inner-product index
"""

import logging
import re

import numpy as np

logger = logging.getLogger(__name__)

MIN_BOILERPLATE_WORDS = 6   # ignore very short sentences like "Thank you."
CHUNK_TARGET_WORDS = 40     # roughly 55 tokens; picked by experiment, see EVALUATION.md
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def split_sentences(text):
    return [s.strip() for s in SENTENCE_SPLIT.split(text) if s.strip()]


def sentence_key(sentence):
    """Lowercase, letters/digits only. Used to spot the exact same sentence in
    different files even if punctuation or spacing changed."""
    return re.sub(r"[^a-z0-9]+", " ", sentence.lower()).strip()


def word_count(text):
    return len(text.split())


def build_transcript_sentences(segments):
    """Whisper segments often cut a sentence in half ("...and redight wear" /
    "out almost twice as fast."). So we join the whole transcript, split it
    into proper sentences, then give each sentence the time span of the
    Whisper segments it touches."""
    full_text = ""
    spans = []  # (char_start, char_end, seconds_start, seconds_end) per segment
    for seg in segments:
        if full_text:
            full_text += " "
        char_start = len(full_text)
        full_text += seg["text"]
        spans.append((char_start, len(full_text), seg["start"], seg["end"]))

    sentences = []
    pos = 0
    for sent in split_sentences(full_text):
        s_start = full_text.find(sent, pos)
        s_end = s_start + len(sent)
        pos = s_end
        touched = [span for span in spans if span[0] < s_end and span[1] > s_start]
        sentences.append({
            "text": sent,
            "page": None,
            "start": touched[0][2],
            "end": touched[-1][3],
            "n_words": word_count(sent),
        })
    return sentences


def build_sentences(doc):
    """Flatten a document's segments into a sentence list with metadata."""
    if doc["modality"] == "audio":
        return build_transcript_sentences(doc["segments"])

    sentences = []
    for seg in doc["segments"]:
        for sent in split_sentences(seg["text"]):
            sentences.append({
                "text": sent,
                "page": seg["page"],
                "start": seg["start"],
                "end": seg["end"],
                "n_words": word_count(sent),
            })
    return sentences


# ---------------------------------------------------------------- boilerplate

def find_boilerplate(documents, min_docs):
    """Return the set of sentence keys that appear in at least `min_docs`
    different submissions. A case prompt pasted into every report shows up in
    many files; real copying usually involves only two or three files."""
    doc_count = {}
    for doc in documents:
        keys = set()
        for sent in doc["sentences"]:
            if sent["n_words"] >= MIN_BOILERPLATE_WORDS:
                keys.add(sentence_key(sent["text"]))
        for key in keys:
            doc_count[key] = doc_count.get(key, 0) + 1

    return {key for key, count in doc_count.items() if count >= min_docs}


def remove_boilerplate(documents, boilerplate_keys):
    for doc in documents:
        kept, removed_words = [], 0
        for sent in doc["sentences"]:
            if sentence_key(sent["text"]) in boilerplate_keys:
                removed_words += sent["n_words"]
            else:
                kept.append(sent)
        doc["sentences"] = kept
        doc["boilerplate_words_removed"] = removed_words
        if removed_words:
            logger.info("%s: removed %d words of shared boilerplate",
                        doc["document_id"], removed_words)


# ---------------------------------------------------------------- chunking

def build_chunks(doc, target_words=CHUNK_TARGET_WORDS):
    """Sliding window over sentences: a new chunk starts at every sentence and
    grows until it has about `target_words` words.

    Why a stride of one sentence: copied text rarely starts where our chunk
    starts. With fixed, back-to-back chunks a copied paragraph gets split
    across two chunks and each half is mixed with unrelated text, which drags
    the cosine score down. Starting a window at every sentence guarantees one
    window lines up with the start of the copied passage."""
    sentences = doc["sentences"]
    chunks = []
    for i in range(len(sentences)):
        sent_ids = []
        words = 0
        j = i
        while j < len(sentences) and (words < target_words or not sent_ids):
            sent_ids.append(j)
            words += sentences[j]["n_words"]
            j += 1

        first, last = sentences[sent_ids[0]], sentences[sent_ids[-1]]
        chunks.append({
            "document_id": doc["document_id"],
            "modality": doc["modality"],
            "text": " ".join(sentences[k]["text"] for k in sent_ids),
            "sentence_ids": sent_ids,
            "page": first["page"],
            "page_end": last["page"],
            "start": first["start"],
            "end": last["end"],
            "n_words": words,
        })

        if j >= len(sentences):
            break  # this window already reaches the end of the document

    return chunks


# ---------------------------------------------------------------- embeddings + index

class Embedder:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model %s", model_name)
        self.model = SentenceTransformer(model_name, device="cpu")

    def encode(self, texts):
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        # normalize_embeddings=True makes every vector length 1, so the
        # dot product of two vectors equals their cosine similarity
        vectors = self.model.encode(texts, batch_size=32, normalize_embeddings=True,
                                    show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)


class VectorIndex:
    """Thin wrapper around a FAISS flat inner-product index.
    Flat = exact brute-force search, fine for thousands of chunks."""

    def __init__(self, dim):
        import faiss

        self.index = faiss.IndexFlatIP(dim)
        self.chunks = []

    def add(self, vectors, chunks):
        if len(chunks) == 0:
            return
        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(self, query_vectors, k):
        k = min(k, self.index.ntotal)
        if k == 0:
            n = len(query_vectors)
            return np.zeros((n, 0), dtype=np.float32), np.zeros((n, 0), dtype=np.int64)
        scores, ids = self.index.search(query_vectors, k)
        return scores, ids
