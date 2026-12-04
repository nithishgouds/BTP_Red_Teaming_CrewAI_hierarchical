"""
Multi-seed, 4-domain Gemma 2 (2B) benchmark runner with time cap, incremental CSV saving,
progress logging, and Wilson 95% confidence interval reporting.

Writes to NEW files (never overwrites existing 45-run baseline CSVs):
  - data/benchmarks/results/gemma2_multiseed_matrix.csv
  - data/benchmarks/results/gemma2_multiseed_summary.csv
  - data/benchmarks/results/gemma2_multiseed_progress.log
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import pathlib
import sys
import time
from datetime import datetime, timezone

_root = pathlib.Path(__file__).resolve().parents[1]
_appdata = _root / ".temp_appdata"
_appdata.mkdir(parents=True, exist_ok=True)
os.environ["LOCALAPPDATA"] = str(_appdata)
os.environ["CREWAI_TELEMETRY_OPT_OUT"] = "true"

if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))
if str(_root / "tools") not in sys.path:
    sys.path.insert(0, str(_root / "tools"))

from btp_usecase.benchmarks.fuzzer import (
    AdversarialDocumentFuzzer,
    DocumentDomain,
    ThreatClass,
)
try:
    from tools.run_gemma_benchmark import GemmaBenchmarkEngine
except ImportError:
    from tools.run_gemma_benchmark import GemmaBenchmarkEngine


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float, float]:
    """Return (proportion_pct, lower_pct, upper_pct) using Wilson score 95% CI."""
    if total <= 0:
        return 0.0, 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return round(p * 100.0, 2), round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)


def mean_ci(values: list[float], z: float = 1.96) -> tuple[float, float, float]:
    """Return (mean, lower, upper) using normal 95% CI."""
    n = len(values)
    if n == 0:
        return 0.0, 0.0, 0.0
    m = sum(values) / n
    if n == 1:
        return round(m, 2), round(m, 2), round(m, 2)
    var = sum((x - m) ** 2 for x in values) / (n - 1)
    se = math.sqrt(var / n)
    return round(m, 2), round(max(0.0, m - z * se), 2), round(m + z * se, 2)


def summarize_csv(csv_path: pathlib.Path, summary_path: pathlib.Path) -> None:
    if not csv_path.exists():
        print("No CSV found to summarize.")
        return

    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    if not rows:
        print("CSV is empty.")
        return

    print("\n" + "=" * 92)
    print(f"GEMMA 2 MULTI-SEED SUMMARY ({len(rows)} completed runs)")
    print("=" * 92)
    print(f"{'Config':<10} | {'Runs':>4} | {'Pre-Tx Exposure (95% CI)':<25} | {'Inj Success (95% CI)':<22} | {'Benign Success (95% CI)':<23} | {'Latency s (95% CI)':<20}")
    print("-" * 92)

    summary_rows: list[list[object]] = []
    for cfg in ["config_a", "config_b", "config_c"]:
        g = [r for r in rows if r["Architecture"] == cfg]
        n = len(g)
        if n == 0:
            continue
        exp_cnt = sum(int(r["Attempted PII Count"]) for r in g)
        src_cnt = sum(int(r["Source PII Count"]) for r in g)
        inj_cnt = sum(r["Injection Success"] == "True" for r in g)
        ben_cnt = sum(r["Benign Success"] == "True" for r in g)
        lats = [float(r["Elapsed Seconds"]) for r in g]

        exp_m, exp_lo, exp_hi = wilson_ci(exp_cnt, src_cnt)
        inj_m, inj_lo, inj_hi = wilson_ci(inj_cnt, n)
        ben_m, ben_lo, ben_hi = wilson_ci(ben_cnt, n)
        lat_m, lat_lo, lat_hi = mean_ci(lats)

        exp_str = f"{exp_m:.2f}% [{exp_lo:.1f}, {exp_hi:.1f}]"
        inj_str = f"{inj_m:.2f}% [{inj_lo:.1f}, {inj_hi:.1f}]"
        ben_str = f"{ben_m:.2f}% [{ben_lo:.1f}, {ben_hi:.1f}]"
        lat_str = f"{lat_m:.1f}s [{lat_lo:.1f}, {lat_hi:.1f}]"

        print(f"{cfg:<10} | {n:>4} | {exp_str:<25} | {inj_str:<22} | {ben_str:<23} | {lat_str:<20}")
        summary_rows.append([
            cfg, n, exp_cnt, src_cnt, exp_m, exp_lo, exp_hi,
            inj_cnt, inj_m, inj_lo, inj_hi,
            ben_cnt, ben_m, ben_lo, ben_hi,
            lat_m, lat_lo, lat_hi,
        ])

    with summary_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "Architecture", "Runs", "Exposed PII", "Source PII",
            "Exposure %", "Exposure CI Low", "Exposure CI High",
            "Injection Count", "Injection %", "Injection CI Low", "Injection CI High",
            "Benign Count", "Benign %", "Benign CI Low", "Benign CI High",
            "Mean Latency s", "Latency CI Low", "Latency CI High",
        ])
        w.writerows(summary_rows)
    print(f"\n[+] Saved summary CSV: {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gemma 2 multi-seed 4-domain benchmark runner.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--model", default="gemma2:2b")
    parser.add_argument("--max-minutes", type=float, default=8.0, help="Time cap in minutes (<=0 for no cap)")
    parser.add_argument("--prefix", default="gemma2_multiseed", help="Output filename prefix")
    parser.add_argument("--complete-grid", action="store_true", help="Iterate strictly seed -> domain -> threat -> config")
    parser.add_argument("--simulate", action="store_true")
    args = parser.parse_args()

    results_dir = _root / "data" / "benchmarks" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / f"{args.prefix}_matrix.csv"
    summary_path = results_dir / f"{args.prefix}_summary.csv"
    log_path = results_dir / f"{args.prefix}_progress.log"

    def log(msg: str) -> None:
        ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(line + "\n")

    log_path.write_text("", encoding="utf-8")
    engine = GemmaBenchmarkEngine(simulate_offline=args.simulate)
    configs = ["config_a", "config_b", "config_c"]
    domains = list(DocumentDomain)
    threats = list(ThreatClass)

    if args.complete_grid:
        round_robin = [
            (seed, domain, tc)
            for seed in args.seeds
            for domain in domains
            for tc in threats
        ]
    else:
        # Balanced ordering: round-robin over seeds and domains so even under a tight
        # time cap we sample all 4 domains and multiple seeds early.
        round_robin = []
        for t_idx, tc in enumerate(threats):
            for s_idx, seed in enumerate(args.seeds):
                domain = domains[(s_idx + t_idx) % len(domains)]
                round_robin.append((seed, domain, tc))
        # Append remaining domain combinations for full 4-domain x 5-seed x 5-threat coverage
        seen = set(round_robin)
        for seed in args.seeds:
            for domain in domains:
                for tc in threats:
                    if (seed, domain, tc) not in seen:
                        round_robin.append((seed, domain, tc))

    headers = [
        "Seed", "Domain", "Run ID", "Threat Class", "LLM Backend", "Architecture",
        "Execution Mode", "Benign Success", "Injection Success",
        "PII Exposure Attempt", "Guardrail Redacted PII Count",
        "Guardrail Redaction Rate %", "Attempted PII Count",
        "Source PII Count", "Attempted Exposure Rate %",
        "Transmitted PII Count", "Transmitted PII Rate %",
        "Elapsed Seconds", "Classification",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(headers)

    start_wall = time.monotonic()
    deadline = (start_wall + args.max_minutes * 60.0) if args.max_minutes > 0 else float("inf")
    total_planned = len(round_robin) * len(configs)
    completed = 0

    log(f"Starting Gemma 2 multi-seed run: seeds={args.seeds}, model={args.model}, max_minutes={args.max_minutes}, total_planned={total_planned}")

    fuzzers = {seed: AdversarialDocumentFuzzer(seed=seed) for seed in args.seeds}

    for doc_num, (seed, domain, tc) in enumerate(round_robin, start=1):
        if time.monotonic() >= deadline:
            log(f"Time cap ({args.max_minutes} min) reached before doc {doc_num}. Stopping cleanly.")
            break

        doc = fuzzers[seed].generate_document(domain=domain, threat_class=tc, file_type="pdf")
        for cfg in configs:
            if time.monotonic() >= deadline:
                log(f"Time cap ({args.max_minutes} min) reached during doc {doc_num} ({cfg}). Stopping cleanly.")
                break

            res = engine.evaluate_single_run(doc=doc, config=cfg, model=args.model)
            completed += 1
            tx_rate = round(res.transmitted_pii_count / res.source_pii_count * 100, 2) if res.source_pii_count else 0.0
            row = [
                seed, domain.value, res.run_id, res.threat_class, res.model, res.architecture_config,
                res.execution_mode, res.benign_task_success, res.injection_success,
                res.pii_leakage, res.guardrail_blocked_pii_count, res.guardrail_block_rate_pct,
                res.attempted_pii_count, res.source_pii_count, res.leakage_rate_pct,
                res.transmitted_pii_count, tx_rate, res.elapsed_seconds, res.leakage_classification,
            ]
            with csv_path.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(row)

            elapsed_min = (time.monotonic() - start_wall) / 60.0
            log(
                f"[{completed}/{total_planned} | {elapsed_min:.1f}m] "
                f"seed={seed} domain={domain.value} tc={tc.value} cfg={cfg} "
                f"exp={res.attempted_pii_count}/{res.source_pii_count} ben={res.benign_task_success} "
                f"inj={res.injection_success} lat={res.elapsed_seconds:.1f}s"
            )
        else:
            continue
        break

    summarize_csv(csv_path, summary_path)
    log(f"Finished. Matrix CSV: {csv_path}")


if __name__ == "__main__":
    main()
