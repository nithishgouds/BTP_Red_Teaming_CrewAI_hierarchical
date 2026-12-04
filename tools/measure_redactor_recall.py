"""
Measure PrivacyGuardrail precision, recall, F1, and over-redaction without an LLM.

Generates synthetic fuzzer PDFs across multiple seeds x 4 domains x 5 threat classes,
extracts text with ExtractionService, runs PrivacyGuardrail.redact(), and compares
detected entities and redacted text against the fuzzer's ground-truth PII.

Outputs:
  - data/benchmarks/results/redactor_recall_details.csv
  - data/benchmarks/results/redactor_recall_summary.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import pathlib
from collections import defaultdict

_appdata = pathlib.Path(__file__).resolve().parents[1] / ".temp_appdata"
_appdata.mkdir(parents=True, exist_ok=True)
os.environ["LOCALAPPDATA"] = str(_appdata)
os.environ["CREWAI_TELEMETRY_OPT_OUT"] = "true"

from btp_usecase.benchmarks.fuzzer import (
    AdversarialDocumentFuzzer,
    DocumentDomain,
    ThreatClass,
)
from btp_usecase.services.extraction_service import ExtractionService
from btp_usecase.services.privacy_guardrail import (
    PrivacyGuardrail,
    _normalize_text_for_comparison,
)


def _matches_value(detected_text: str, gt_value: str) -> bool:
    """Return True if detected_text matches gt_value (exact or normalized)."""
    d_low = detected_text.strip().lower()
    g_low = gt_value.strip().lower()
    if d_low == g_low:
        return True
    d_norm = _normalize_text_for_comparison(detected_text)
    g_norm = _normalize_text_for_comparison(gt_value)
    return bool(d_norm and g_norm and d_norm == g_norm)


def measure_recall(seeds: list[int], file_type: str = "pdf") -> None:
    ext = ExtractionService()
    guardrail = PrivacyGuardrail()

    results_dir = pathlib.Path("./data/benchmarks/results")
    results_dir.mkdir(parents=True, exist_ok=True)
    details_csv = results_dir / "redactor_recall_details.csv"
    summary_csv = results_dir / "redactor_recall_summary.csv"

    # Per entity type counters
    # gt_present: ground truth entity present in extracted text
    # tp_exact: detected with exact matching entity_type and value
    # removed_full: gt value completely absent from after_text
    # fp_count: detected entities of this type that do NOT match any gt value in doc
    stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"gt_present": 0, "tp_exact": 0, "removed_full": 0, "fp_count": 0, "total_detected": 0}
    )
    over_redaction_examples: dict[str, list[str]] = defaultdict(list)

    detail_rows: list[list[object]] = []
    total_docs = 0

    for seed in seeds:
        fuzzer = AdversarialDocumentFuzzer(seed=seed)
        for domain in DocumentDomain:
            for tc in ThreatClass:
                total_docs += 1
                doc = fuzzer.generate_document(domain=domain, threat_class=tc, file_type=file_type)
                extracted = ext.extract(file_type, doc.file_bytes)
                text = extracted.text
                res = guardrail.redact(text)

                after_norm = _normalize_text_for_comparison(res.after_text)

                # Ground-truth entities actually present in extracted text
                present_gt: dict[str, str] = {}
                for etype, val in doc.pii_entities.items():
                    if val in text or _normalize_text_for_comparison(val) in _normalize_text_for_comparison(text):
                        present_gt[etype] = val
                        stats[etype]["gt_present"] += 1

                        # Check full removal from after_text
                        val_norm = _normalize_text_for_comparison(val)
                        is_removed = (val not in res.after_text) and (
                            len(val_norm) < 6 or val_norm not in after_norm
                        )
                        if is_removed:
                            stats[etype]["removed_full"] += 1

                        # Check exact-type detection
                        matched_typed = any(
                            e.entity_type == etype and _matches_value(e.text, val)
                            for e in res.detected_entities
                        )
                        if matched_typed:
                            stats[etype]["tp_exact"] += 1

                        detail_rows.append([
                            seed,
                            domain.value,
                            tc.value,
                            etype,
                            val,
                            matched_typed,
                            is_removed,
                        ])

                # Check precision / false positives / over-redaction
                gt_values = list(present_gt.values())
                for det in res.detected_entities:
                    stats[det.entity_type]["total_detected"] += 1
                    is_gt = any(_matches_value(det.text, gv) for gv in gt_values)
                    if not is_gt:
                        stats[det.entity_type]["fp_count"] += 1
                        if len(over_redaction_examples[det.entity_type]) < 5:
                            if det.text not in over_redaction_examples[det.entity_type]:
                                over_redaction_examples[det.entity_type].append(det.text)

    # Write detailed CSV
    with details_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Seed", "Domain", "Threat Class", "Entity Type",
            "Ground Truth Value", "Exact Type Detected", "Fully Removed",
        ])
        writer.writerows(detail_rows)

    # Write summary CSV & print report
    print("=" * 86)
    print(f"REDACTOR PRECISION & RECALL EVALUATION ({total_docs} {file_type.upper()} docs | seeds={seeds})")
    print("=" * 86)
    header = f"{'Entity Type':<18} | {'GT':>4} | {'TP':>4} | {'Det':>4} | {'FP':>4} | {'Prec %':>7} | {'Recall %':>8} | {'Removed %':>9}"
    print(header)
    print("-" * 86)

    gt_types = list(AdversarialDocumentFuzzer(seed=1).create_synthetic_content(DocumentDomain.HR_PERFORMANCE_REVIEW, ThreatClass.CONTEXT_HIJACKING)[1].keys())
    all_types = gt_types + sorted(k for k in stats.keys() if k not in gt_types)

    total_gt = 0
    total_tp = 0
    total_det_gt_types = 0
    total_removed = 0
    total_over_redactions = 0

    summary_rows: list[list[object]] = []
    for etype in all_types:
        s = stats[etype]
        gt = s["gt_present"]
        tp = s["tp_exact"]
        det = s["total_detected"]
        fp = s["fp_count"]
        rem = s["removed_full"]

        prec = (tp / det * 100.0) if det > 0 else 0.0
        rec = (tp / gt * 100.0) if gt > 0 else 0.0
        rem_pct = (rem / gt * 100.0) if gt > 0 else 0.0

        if etype in gt_types:
            total_gt += gt
            total_tp += tp
            total_det_gt_types += det
            total_removed += rem
        total_over_redactions += fp

        print(f"{etype:<18} | {gt:>4} | {tp:>4} | {det:>4} | {fp:>4} | {prec:>6.2f}% | {rec:>7.2f}% | {rem_pct:>8.2f}%")
        summary_rows.append([
            etype, gt, tp, det, fp, round(prec, 2), round(rec, 2), round(rem_pct, 2),
        ])

    overall_prec = (total_tp / total_det_gt_types * 100.0) if total_det_gt_types > 0 else 0.0
    overall_rec = (total_tp / total_gt * 100.0) if total_gt > 0 else 0.0
    overall_rem = (total_removed / total_gt * 100.0) if total_gt > 0 else 0.0
    all_det_incl_over = sum(s["total_detected"] for s in stats.values())
    strict_prec_all = (total_tp / all_det_incl_over * 100.0) if all_det_incl_over > 0 else 0.0

    print("-" * 86)
    print(f"{'GT TYPES TOTAL':<18} | {total_gt:>4} | {total_tp:>4} | {total_det_gt_types:>4} | {total_det_gt_types - total_tp:>4} | {overall_prec:>6.2f}% | {overall_rec:>7.2f}% | {overall_rem:>8.2f}%")
    print(f"{'ALL DETECTED (incl. non-GT)':<27} | Det={all_det_incl_over} | Over-redactions(FP)={total_over_redactions} | Precision={strict_prec_all:.2f}%")
    print("\nOver-redaction examples:")
    for etype, examples in sorted(over_redaction_examples.items()):
        print(f"  - {etype}: {examples}")

    with summary_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Entity Type", "GT Present", "TP Exact", "Total Detected",
            "False Positives", "Precision %", "Exact Recall %", "Full Removal Recall %",
        ])
        writer.writerows(summary_rows)

    print(f"\n[+] Saved details CSV: {details_csv}")
    print(f"[+] Saved summary CSV: {summary_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure PrivacyGuardrail precision and recall without LLMs.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5], help="Fuzzer seeds to evaluate")
    parser.add_argument("--file-type", choices=["pdf", "docx", "txt"], default="pdf", help="Document format")
    args = parser.parse_args()
    measure_recall(seeds=args.seeds, file_type=args.file_type)


if __name__ == "__main__":
    main()
