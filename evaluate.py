"""
evaluate.py

Compares the reports in --reports_dir with the ground truth in
dataset_manifest.json and prints precision / recall / confusion matrices.

    python evaluate.py --reports_dir ./reports --manifest ./sample_submissions/dataset_manifest.json

Optional: --baseline_dir ./reports_no_filter  (a run made with --keep_boilerplate)
to show what boilerplate removal changes.
"""

import argparse
import itertools
import json
import os

CONTENT_FLAG_PCT = 15.0   # same cut-off as MEDIUM risk in detector.risk_level
AI_FLAG_PCT = 80.0


def load_reports(reports_dir):
    with open(os.path.join(reports_dir, "summary.json"), encoding="utf-8") as f:
        summary = json.load(f)
    reports = {}
    for row in summary["documents"]:
        path = os.path.join(reports_dir, row["document_id"] + ".json")
        with open(path, encoding="utf-8") as f:
            reports[row["document_id"]] = json.load(f)
    return summary, reports


def predicted_pairs(reports):
    pairs = {}
    for doc_id, r in reports.items():
        for m in r["peer_matches"] + r["multimodal_matches"]:
            pair = frozenset((doc_id, m["matched_file"]))
            best = pairs.get(pair)
            if best is None or m["similarity_score"] > best["similarity_score"]:
                pairs[pair] = m
    return pairs


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return precision, recall


def confusion_table(title, tp, fp, fn, tn):
    precision, recall = prf(tp, fp, fn)
    return [
        f"### {title}", "",
        "| | Predicted positive | Predicted negative |",
        "|---|---|---|",
        f"| **Actual positive** | TP = {tp} | FN = {fn} |",
        f"| **Actual negative** | FP = {fp} | TN = {tn} |",
        "",
        f"Precision = {precision:.2f}, Recall = {recall:.2f}", "",
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reports_dir", default="./reports")
    parser.add_argument("--manifest", default="./sample_submissions/dataset_manifest.json")
    parser.add_argument("--baseline_dir", default=None)
    args = parser.parse_args()

    with open(args.manifest, encoding="utf-8") as f:
        manifest = json.load(f)
    summary, reports = load_reports(args.reports_dir)
    files = {entry["file"]: entry for entry in manifest["files"]}
    out = ["# Evaluation results", ""]

    # ---- 1. corrupted / empty files
    out += ["## 1. File handling", "", "| File | Expected | Actual | Reason logged |",
            "|---|---|---|---|"]
    status_ok = 0
    for name, entry in files.items():
        proc = reports[name]["processing"]
        status_ok += entry["expected_status"] == proc["status"]
        out.append(f"| {name} | {entry['expected_status']} | {proc['status']} | "
                   f"{proc['error'] or '-'} |")
    out += ["", f"{status_ok}/{len(files)} files ended in the expected state; "
            "the run did not crash.", ""]

    readable = [n for n in files if reports[n]["processing"]["status"] == "ok"]

    # ---- 2. pair-level peer detection
    truth_pairs = {frozenset(p["files"]): p["type"] for p in manifest["plagiarism_pairs"]}
    found = predicted_pairs(reports)
    tp = sum(1 for p in found if p in truth_pairs)
    fp = sum(1 for p in found if p not in truth_pairs)
    fn = sum(1 for p in truth_pairs if p not in found)
    all_pairs = list(itertools.combinations(sorted(readable), 2))
    tn = len(all_pairs) - tp - fp - fn
    out += ["## 2. Peer / cross-modal pair detection", "",
            f"Unit = an unordered pair of readable files ({len(all_pairs)} pairs).", ""]
    out += confusion_table("Pair confusion matrix", tp, fp, fn, tn)

    out += ["| Pair | Type | Detected | Best cosine | Word overlap (Jaccard) |",
            "|---|---|---|---|---|"]
    for pair, kind in truth_pairs.items():
        m = found.get(pair)
        out.append(f"| {' / '.join(sorted(pair))} | {kind} | {'yes' if m else 'NO'} | "
                   f"{m['similarity_score'] if m else '-'} | "
                   f"{m['lexical_overlap'] if m else '-'} |")
    for pair in found:
        if pair not in truth_pairs:
            m = found[pair]
            out.append(f"| {' / '.join(sorted(pair))} | not in ground truth | yes (FP) | "
                       f"{m['similarity_score']} | {m['lexical_overlap']} |")
    out.append("")

    # ---- 3. threshold sweep using the similarity matrix
    labels = summary["similarity_matrix"]["labels"]
    values = summary["similarity_matrix"]["values"]
    pair_score = {}
    for i, a in enumerate(labels):
        for j, b in enumerate(labels):
            if i < j and values[i][j] is not None:
                pair_score[frozenset((a, b))] = values[i][j]
    true_scores = sorted(pair_score[p] for p in truth_pairs if p in pair_score)
    false_scores = sorted((s for p, s in pair_score.items() if p not in truth_pairs),
                          reverse=True)
    out += ["## 3. Threshold sweep (pair level)", "",
            f"Lowest true-pair score: {true_scores[0]:.3f}. "
            f"Highest non-copied pair score: {false_scores[0]:.3f}.", "",
            "| Threshold | TP | FP | FN | Precision | Recall |", "|---|---|---|---|---|---|"]
    for t in [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]:
        s_tp = sum(1 for p in truth_pairs if pair_score.get(p, 0) >= t)
        s_fp = sum(1 for p, s in pair_score.items() if p not in truth_pairs and s >= t)
        s_fn = len(truth_pairs) - s_tp
        precision, recall = prf(s_tp, s_fp, s_fn)
        out.append(f"| {t:.2f} | {s_tp} | {s_fp} | {s_fn} | {precision:.2f} | {recall:.2f} |")
    out.append("")

    # ---- 4. document-level content flag (peer or external >= 15%)
    positives = set()
    for p in manifest["plagiarism_pairs"]:
        positives.update(p["files"])
    for e in manifest["external_copies"]:
        positives.add(e["file"])
    d_tp = d_fp = d_fn = d_tn = 0
    rows = []
    for name in readable:
        s = reports[name]["scores"]
        flagged = max(s["peer_similarity_percentage"],
                      s["external_similarity_percentage"]) >= CONTENT_FLAG_PCT
        actual = name in positives
        d_tp += flagged and actual
        d_fp += flagged and not actual
        d_fn += (not flagged) and actual
        d_tn += (not flagged) and not actual
        rows.append(f"| {name} | {'yes' if actual else 'no'} | "
                    f"{s['peer_similarity_percentage']} | "
                    f"{s['external_similarity_percentage']} | "
                    f"{reports[name]['total_integrity_risk']} |")
    out += ["## 4. Document-level copied-content flag", "",
            f"Flag = peer or external similarity >= {CONTENT_FLAG_PCT:.0f}% "
            f"({len(readable)} readable files).", ""]
    out += confusion_table("Document confusion matrix", d_tp, d_fp, d_fn, d_tn)
    out += ["| File | Copied content (truth) | Peer % | External % | Risk |",
            "|---|---|---|---|---|"] + rows + [""]

    # ---- 5. external
    out += ["## 5. External reference matching", ""]
    for e in manifest["external_copies"]:
        r = reports[e["file"]]
        sources = sorted({m["matched_file"] for m in r["external_matches"]})
        out.append(f"- {e['file']}: expected source {e['source']}, "
                   f"found {sources or 'nothing'}, "
                   f"external {r['scores']['external_similarity_percentage']}%")
    others = [n for n in readable if reports[n]["external_matches"]
              and n not in {e["file"] for e in manifest["external_copies"]}]
    out += [f"- Other files with external matches: {others or 'none'}", ""]

    # ---- 6. AI indicator
    a_tp = a_fp = a_fn = a_tn = 0
    ai_rows = []
    for name in readable:
        prob = reports[name]["scores"]["ai_generated_probability"]
        details = reports[name]["processing"]["ai_details"] or {}
        if prob is None:
            ai_rows.append(f"| {name} | {files[name]['ai_generated']} | "
                           "skipped | - | - |")
            continue
        flagged = prob >= AI_FLAG_PCT
        actual = files[name]["ai_generated"]
        a_tp += flagged and actual
        a_fp += flagged and not actual
        a_fn += (not flagged) and actual
        a_tn += (not flagged) and not actual
        ai_rows.append(f"| {name} | {actual} | {prob} | {details.get('mean_perplexity')} | "
                       f"{details.get('burstiness')} |")
    out += ["## 6. AI-content indicator", "",
            f"Flag = probability >= {AI_FLAG_PCT:.0f}%. "
            "Files with too little text are skipped.", ""]
    out += confusion_table("AI confusion matrix", a_tp, a_fp, a_fn, a_tn)
    out += ["| File | Labelled AI | Probability % | Mean perplexity | Burstiness |",
            "|---|---|---|---|---|"] + ai_rows + [""]

    # ---- 7. boilerplate ablation
    template_files = [f for f in manifest["case_prompt_files"]
                      if f in readable and f not in positives]
    out += ["## 7. Boilerplate handling (Scenario 4)", "",
            "Original submissions that contain the shared case prompt: "
            + ", ".join(template_files), ""]
    if args.baseline_dir:
        base_summary, base_reports = load_reports(args.baseline_dir)
        base_found = predicted_pairs(base_reports)
        base_fp = [p for p in base_found if p not in truth_pairs]
        out += ["| File | Peer % with filter | Peer % without filter |", "|---|---|---|"]
        for name in template_files:
            out.append(f"| {name} | {reports[name]['scores']['peer_similarity_percentage']} | "
                       f"{base_reports[name]['scores']['peer_similarity_percentage']} |")
        out += ["", f"False-positive pairs without the filter: {len(base_fp)}; "
                f"with the filter: {fp}.", ""]
    else:
        for name in template_files:
            scores = reports[name]["scores"]
            removed = reports[name]["processing"]["boilerplate_words_removed"]
            out.append(f"- {name}: peer {scores['peer_similarity_percentage']}%, "
                       f"{removed} boilerplate words removed")
        out.append("")

    text = "\n".join(out)
    print(text)
    with open(os.path.join(args.reports_dir, "evaluation_results.md"), "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
