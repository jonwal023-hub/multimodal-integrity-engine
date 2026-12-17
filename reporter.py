"""
reporter.py

Builds the per-document JSON report (fixed schema), a Markdown version for
human reviewers, and a batch summary with a document-to-document similarity
matrix.
"""

import json
import os

MIN_ORIGINAL_WORDS = 25  # below this, a file is basically just the case prompt


def format_timestamp(seconds):
    seconds = int(round(seconds or 0))
    return f"{seconds // 3600:02d}:{(seconds % 3600) // 60:02d}:{seconds % 60:02d}"


def format_pages(chunk):
    if chunk["page_end"] and chunk["page_end"] != chunk["page"]:
        return f"{chunk['page']}-{chunk['page_end']}"
    return chunk["page"]


def chunk_location(chunk, prefix):
    """Location fields for one side of a match: a page for documents, a time
    range for video transcripts."""
    if chunk["modality"] == "audio":
        return {f"{prefix}_timestamp":
                f"{format_timestamp(chunk['start'])} - {format_timestamp(chunk['end'])}"}
    return {f"{prefix}_page": format_pages(chunk)}


def match_entry(score, q_chunk, m_chunk, jaccard_fn):
    location = {}
    location.update(chunk_location(q_chunk, "query"))
    location.update(chunk_location(m_chunk, "matched"))
    return {
        "matched_file": m_chunk["document_id"],
        "similarity_score": round(score, 3),
        "lexical_overlap": round(jaccard_fn(q_chunk["text"], m_chunk["text"]), 3),
        "query_passage": q_chunk["text"],
        "matched_passage": m_chunk["text"],
        "location": location,
    }


def describe_location(entry):
    loc = entry["location"]
    query = (f"page {loc['query_page']}" if "query_page" in loc
             else f"{loc.get('query_timestamp')}")
    matched = (f"page {loc['matched_page']}" if "matched_page" in loc
               else f"{loc.get('matched_timestamp')}" if "matched_timestamp" in loc
               else "reference text")
    return query, matched


def build_explanation(doc, report, ai_details):
    if doc["status"] != "ok":
        return (f"File could not be processed: {doc['error']}. "
                "It was not scored; please check the original upload manually.")

    parts = []
    scores = report["scores"]
    words_left = report["processing"]["words_scored"]
    if doc.get("boilerplate_words_removed") and words_left < MIN_ORIGINAL_WORDS:
        return (f"Only {words_left} words are left after removing "
                f"{doc['boilerplate_words_removed']} words of shared case-prompt text. "
                "The submission may contain no original answer; please check it manually.")
    all_peer = report["peer_matches"] + report["multimodal_matches"]

    if all_peer:
        files = sorted({m["matched_file"] for m in all_peer})
        best = max(all_peer, key=lambda m: m["similarity_score"])
        q_loc, m_loc = describe_location(best)
        parts.append(
            f"{scores['peer_similarity_percentage']}% of the text closely matches "
            f"{len(files)} other submission(s): {', '.join(files)}. "
            f"Strongest match: {q_loc} of this file vs {m_loc} of {best['matched_file']} "
            f"(cosine {best['similarity_score']}, word overlap {best['lexical_overlap']})."
        )
        if best["lexical_overlap"] < 0.5:
            parts.append("Word overlap is low while meaning is close, which suggests "
                         "paraphrasing rather than a direct copy.")
        if report["multimodal_matches"]:
            parts.append("At least one match crosses formats (video transcript vs written "
                         "document); compare the timestamp against the page reference.")
        parts.append("Similarity is symmetric, so the report cannot tell who copied whom; "
                     "check submission times.")
    else:
        parts.append("No passages matched other submissions above the threshold.")

    if report["external_matches"]:
        sources = sorted({m["matched_file"] for m in report["external_matches"]})
        parts.append(f"{scores['external_similarity_percentage']}% of the text matches "
                     f"reference material: {', '.join(sources)}.")

    ai_prob = scores["ai_generated_probability"]
    if ai_prob is None:
        parts.append("AI-content estimate skipped (too little text).")
    elif ai_prob >= 80:
        parts.append(f"AI-content indicator is high ({ai_prob}%): perplexity "
                     f"{ai_details['mean_perplexity']}, burstiness {ai_details['burstiness']}. "
                     "Treat as a prompt for review, not evidence.")

    if doc.get("boilerplate_words_removed"):
        parts.append(f"{doc['boilerplate_words_removed']} words of shared case-prompt "
                     "boilerplate were excluded before scoring.")
    return " ".join(parts)


def build_report(doc, peer_result, external_result, ai_details, risk, jaccard_fn):
    peer_matches, multimodal_matches, external_matches = [], [], []

    for _, matches in (peer_result or {}).get("matches", {}).items():
        for score, q_chunk, m_chunk in matches:
            entry = match_entry(score, q_chunk, m_chunk, jaccard_fn)
            # "multimodal" = one side is a video transcript, the other a document
            if q_chunk["modality"] != m_chunk["modality"]:
                multimodal_matches.append(entry)
            else:
                peer_matches.append(entry)

    for _, matches in (external_result or {}).get("matches", {}).items():
        for score, q_chunk, m_chunk in matches:
            entry = match_entry(score, q_chunk, m_chunk, jaccard_fn)
            entry["location"].pop("matched_page", None)  # .txt references have no pages
            external_matches.append(entry)

    for match_list in (peer_matches, multimodal_matches, external_matches):
        match_list.sort(key=lambda m: m["similarity_score"], reverse=True)

    ok = doc["status"] == "ok"
    report = {
        "document_id": doc["document_id"],
        "total_integrity_risk": risk if ok else "UNSCORED",
        "scores": {
            "peer_similarity_percentage": peer_result["percentage"] if ok else None,
            "external_similarity_percentage": external_result["percentage"] if ok else None,
            "ai_generated_probability": (ai_details or {}).get("probability") if ok else None,
        },
        "peer_matches": peer_matches,
        "multimodal_matches": multimodal_matches,
        "explanations": "",
        # extra fields (not in the brief's example, documented in README)
        "external_matches": external_matches,
        "processing": {
            "status": doc["status"],
            "error": doc["error"],
            "file_type": doc["file_type"],
            "boilerplate_words_removed": doc.get("boilerplate_words_removed", 0),
            "words_scored": sum(s["n_words"] for s in doc.get("sentences", [])),
            "ai_details": ai_details,
        },
    }
    report["explanations"] = build_explanation(doc, report, ai_details or {})
    return report


# ---------------------------------------------------------------- markdown

def _quote(text):
    return "\n".join("> " + line for line in text.splitlines())


def _match_section(title, matches):
    lines = [f"## {title}", ""]
    if not matches:
        lines += ["None found.", ""]
        return lines
    for n, m in enumerate(matches, start=1):
        q_loc, m_loc = describe_location(m)
        lines += [
            f"### {n}. {m['matched_file']}  (cosine {m['similarity_score']}, "
            f"word overlap {m['lexical_overlap']})",
            "",
            f"**This file, {q_loc}:**",
            "",
            _quote(m["query_passage"]),
            "",
            f"**{m['matched_file']}, {m_loc}:**",
            "",
            _quote(m["matched_passage"]),
            "",
        ]
    return lines


def report_to_markdown(report):
    s = report["scores"]
    proc = report["processing"]

    def fmt(value):
        return "n/a" if value is None else f"{value}%"

    lines = [
        f"# Integrity report: {report['document_id']}",
        "",
        f"**Overall risk: {report['total_integrity_risk']}**",
        "",
        "| Signal | Score |",
        "|---|---|",
        f"| Peer similarity | {fmt(s['peer_similarity_percentage'])} |",
        f"| External reference similarity | {fmt(s['external_similarity_percentage'])} |",
        f"| AI-content likelihood (indicator only) | {fmt(s['ai_generated_probability'])} |",
        "",
        "## Summary",
        "",
        report["explanations"],
        "",
    ]
    lines += _match_section("Peer matches (document to document)", report["peer_matches"])
    lines += _match_section("Cross-modal matches (video and documents)",
                            report["multimodal_matches"])
    lines += _match_section("External reference matches", report["external_matches"])

    ai = proc.get("ai_details") or {}
    lines += [
        "## Processing notes",
        "",
        f"- Status: {proc['status']}" + (f" ({proc['error']})" if proc["error"] else ""),
        f"- Words scored: {proc['words_scored']}",
        f"- Boilerplate words removed: {proc['boilerplate_words_removed']}",
    ]
    if ai:
        lines.append(f"- AI heuristic: mean perplexity {ai.get('mean_perplexity')}, "
                     f"burstiness {ai.get('burstiness')}, "
                     f"sentences scored {ai.get('sentences_scored')} {ai.get('note') or ''}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------- writing files

def write_document_reports(reports, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    for report in reports:
        base = os.path.join(output_dir, report["document_id"])
        with open(base + ".json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        with open(base + ".md", "w", encoding="utf-8") as f:
            f.write(report_to_markdown(report))


def write_summary(reports, pair_max, output_dir, settings):
    doc_ids = [r["document_id"] for r in reports]
    failed = {r["document_id"] for r in reports if r["processing"]["status"] != "ok"}

    matrix = []
    for a in doc_ids:
        row = []
        for b in doc_ids:
            # diagonal (self) and unreadable files have no score
            if a == b or a in failed or b in failed:
                row.append(None)
            else:
                row.append(round(pair_max.get(tuple(sorted((a, b))), 0.0), 3))
        matrix.append(row)

    rows = []
    for r in reports:
        matched = sorted({m["matched_file"] for m in r["peer_matches"] + r["multimodal_matches"]})
        rows.append({
            "document_id": r["document_id"],
            "status": r["processing"]["status"],
            "risk": r["total_integrity_risk"],
            "peer_similarity_percentage": r["scores"]["peer_similarity_percentage"],
            "external_similarity_percentage": r["scores"]["external_similarity_percentage"],
            "ai_generated_probability": r["scores"]["ai_generated_probability"],
            "matched_files": matched,
            "error": r["processing"]["error"],
        })

    summary = {"settings": settings, "documents": rows,
               "similarity_matrix": {"labels": doc_ids, "values": matrix}}
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    def fmt(value):
        return "-" if value is None else str(value)

    lines = [
        "# Batch integrity summary",
        "",
        f"Files: {len(reports)} | "
        f"HIGH: {sum(r['risk'] == 'HIGH' for r in rows)} | "
        f"MEDIUM: {sum(r['risk'] == 'MEDIUM' for r in rows)} | "
        f"LOW: {sum(r['risk'] == 'LOW' for r in rows)} | "
        f"UNSCORED: {sum(r['risk'] == 'UNSCORED' for r in rows)}",
        "",
        f"Match threshold: cosine >= {settings['match_threshold']}. "
        f"Boilerplate = sentence found in >= {settings['boilerplate_min_docs']} files.",
        "",
        "| # | File | Risk | Peer % | External % | AI % | Matched with | Note |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for n, r in enumerate(rows, start=1):
        lines.append(
            f"| {n} | {r['document_id']} | {r['risk']} | {fmt(r['peer_similarity_percentage'])} "
            f"| {fmt(r['external_similarity_percentage'])} | {fmt(r['ai_generated_probability'])} "
            f"| {', '.join(r['matched_files']) or '-'} | {r['error'] or ''} |"
        )

    lines += ["", "## Similarity matrix (highest chunk cosine between two files)", "",
              "Rows and columns use the # from the table above.", "",
              "| # | " + " | ".join(str(i) for i in range(1, len(doc_ids) + 1)) + " |",
              "|---" * (len(doc_ids) + 1) + "|"]
    for n, row in enumerate(matrix, start=1):
        cells = []
        for value in row:
            if value is None:
                cells.append("·")
            elif value >= settings["match_threshold"]:
                cells.append(f"**{value:.2f}**")
            else:
                cells.append(f"{value:.2f}")
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    lines.append("")

    with open(os.path.join(output_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
