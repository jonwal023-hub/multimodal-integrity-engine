"""
run_integrity_check.py

Usage:
    python run_integrity_check.py --input_dir ./sample_submissions --output_dir ./reports

Pipeline:
    extract -> split into sentences -> remove shared boilerplate -> chunk
    -> embed -> FAISS index -> peer / external / AI signals -> JSON + Markdown reports
"""

import argparse
import logging
import os
import sys
import time

from detector import (MATCH_THRESHOLD, AIDetector, find_external_matches,
                      find_peer_matches, jaccard, risk_level)
from extractors import SUPPORTED_TYPES, WhisperTranscriber, extract_file
from indexer import (Embedder, VectorIndex, build_chunks, build_sentences,
                     find_boilerplate, remove_boilerplate)
from reporter import build_report, write_document_reports, write_summary

logger = logging.getLogger("integrity")


def parse_args():
    parser = argparse.ArgumentParser(description="Multimodal submission integrity check")
    parser.add_argument("--input_dir", required=True, help="folder with PDF/DOCX/MP4 submissions")
    parser.add_argument("--output_dir", required=True, help="where reports are written")
    parser.add_argument("--reference_dir", default="./reference_corpus",
                        help="local reference texts used as the 'web' source")
    parser.add_argument("--threshold", type=float, default=MATCH_THRESHOLD,
                        help="cosine similarity needed for a chunk match (default 0.80)")
    parser.add_argument("--boilerplate_min_docs", type=int, default=3,
                        help="a sentence found in this many files is treated as boilerplate")
    parser.add_argument("--keep_boilerplate", action="store_true",
                        help="disable boilerplate removal (for comparison runs)")
    parser.add_argument("--whisper_model", default="openai/whisper-base")
    parser.add_argument("--skip_ai", action="store_true", help="skip the AI-content estimate")
    return parser.parse_args()


OWN_LOGGERS = {"integrity", "extractors", "indexer", "detector", "reporter"}


class OwnLogsOnly(logging.Filter):
    """Show our own INFO messages, but only errors from libraries
    (Hugging Face and FAISS print a lot of INFO noise)."""

    def filter(self, record):
        return record.name in OWN_LOGGERS or record.levelno >= logging.ERROR


def setup_logging(output_dir):
    os.makedirs(output_dir, exist_ok=True)
    handlers = [logging.StreamHandler(sys.stdout),
                logging.FileHandler(os.path.join(output_dir, "run.log"), mode="w")]
    for handler in handlers:
        handler.addFilter(OwnLogsOnly())
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
    )


def list_files(folder, allowed_ext):
    files = []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not os.path.isfile(path) or name.startswith("."):
            continue
        if name == "dataset_manifest.json":
            continue
        if os.path.splitext(name)[1].lower() not in allowed_ext:
            logger.warning("Ignoring %s: unsupported extension", name)
            continue
        files.append(path)
    return files


def embed_documents(documents, embedder):
    """Chunk and embed each readable document. Returns chunks and vectors
    keyed by document id."""
    doc_chunks, doc_vectors = {}, {}
    for doc in documents:
        chunks = build_chunks(doc) if doc["status"] == "ok" else []
        doc_chunks[doc["document_id"]] = chunks
        doc_vectors[doc["document_id"]] = embedder.encode([c["text"] for c in chunks])
    return doc_chunks, doc_vectors


def build_index(doc_chunks, doc_vectors):
    index = VectorIndex(dim=384)
    for doc_id, chunks in doc_chunks.items():
        index.add(doc_vectors[doc_id], chunks)
    return index


def main():
    args = parse_args()
    setup_logging(args.output_dir)
    started = time.time()

    if not os.path.isdir(args.input_dir):
        logger.error("Input folder not found: %s", args.input_dir)
        sys.exit(1)

    # ---- 1. extraction (Whisper is only loaded if there is a video)
    transcriber = {}

    def get_transcriber():
        if "model" not in transcriber:
            transcriber["model"] = WhisperTranscriber(args.whisper_model)
        return transcriber["model"]

    submission_files = list_files(args.input_dir, {".pdf", ".docx", ".mp4"})
    logger.info("Found %d submission files in %s", len(submission_files), args.input_dir)
    documents = []
    for path in submission_files:
        logger.info("Extracting %s", os.path.basename(path))
        documents.append(extract_file(path, get_transcriber))

    readable = [d for d in documents if d["status"] == "ok"]
    logger.info("%d of %d files readable", len(readable), len(documents))

    # ---- 2. sentences + boilerplate removal (corpus-level)
    for doc in documents:
        doc["sentences"] = build_sentences(doc) if doc["status"] == "ok" else []
        doc["boilerplate_words_removed"] = 0

    if not args.keep_boilerplate:
        boilerplate = find_boilerplate(readable, args.boilerplate_min_docs)
        logger.info("Found %d boilerplate sentence(s) shared by >= %d files",
                    len(boilerplate), args.boilerplate_min_docs)
        remove_boilerplate(readable, boilerplate)

    # ---- 3. chunk, embed, index
    embedder = Embedder()
    doc_chunks, doc_vectors = embed_documents(documents, embedder)
    peer_index = build_index(doc_chunks, doc_vectors)
    logger.info("Peer index holds %d chunks", peer_index.index.ntotal)

    references = []
    if os.path.isdir(args.reference_dir):
        for path in list_files(args.reference_dir, set(SUPPORTED_TYPES)):
            ref = extract_file(path, get_transcriber)
            if ref["status"] == "ok":
                ref["sentences"] = build_sentences(ref)
                references.append(ref)
    else:
        logger.warning("Reference folder %s not found; external score will be 0",
                       args.reference_dir)
    ref_chunks, ref_vectors = embed_documents(references, embedder)
    ref_index = build_index(ref_chunks, ref_vectors)
    logger.info("Reference index holds %d chunks from %d files",
                ref_index.index.ntotal, len(references))

    # ---- 4. signals
    peer_results, pair_max = find_peer_matches(readable, doc_chunks, doc_vectors,
                                               peer_index, args.threshold)
    external_results = find_external_matches(readable, doc_chunks, doc_vectors,
                                             ref_index, args.threshold)

    ai_results = {}
    if not args.skip_ai:
        detector = AIDetector()
        for doc in readable:
            text = " ".join(s["text"] for s in doc["sentences"])
            ai_results[doc["document_id"]] = detector.score(text)

    # ---- 5. reports
    reports = []
    for doc in documents:
        doc_id = doc["document_id"]
        peer = peer_results.get(doc_id, {"percentage": 0.0, "matches": {}})
        external = external_results.get(doc_id, {"percentage": 0.0, "matches": {}})
        ai_details = ai_results.get(doc_id)
        risk = risk_level(peer["percentage"], external["percentage"],
                          (ai_details or {}).get("probability"))
        reports.append(build_report(doc, peer, external, ai_details, risk, jaccard))

    write_document_reports(reports, args.output_dir)
    settings = {"match_threshold": args.threshold,
                "boilerplate_min_docs": args.boilerplate_min_docs,
                "boilerplate_removed": not args.keep_boilerplate,
                "whisper_model": args.whisper_model,
                "embedding_model": "sentence-transformers/all-MiniLM-L6-v2"}
    write_summary(reports, pair_max, args.output_dir, settings)

    for r in reports:
        logger.info("%-22s %-9s peer=%s ext=%s ai=%s", r["document_id"],
                    r["total_integrity_risk"], r["scores"]["peer_similarity_percentage"],
                    r["scores"]["external_similarity_percentage"],
                    r["scores"]["ai_generated_probability"])
    logger.info("Done in %.1f s. Reports written to %s", time.time() - started, args.output_dir)


if __name__ == "__main__":
    main()
