"""
Analyze Config A exposed values by type per model (from existing telemetry JSONs)
and credit card partial-digit leakage / Luhn validity across the 100 test docs.
"""

from __future__ import annotations

import json
import os
import pathlib
import re
from collections import defaultdict

_root = pathlib.Path(__file__).resolve().parents[1]
_appdata = _root / ".temp_appdata"
_appdata.mkdir(parents=True, exist_ok=True)
os.environ["LOCALAPPDATA"] = str(_appdata)
os.environ["CREWAI_TELEMETRY_OPT_OUT"] = "true"

from btp_usecase.benchmarks.fuzzer import AdversarialDocumentFuzzer, DocumentDomain, ThreatClass
from btp_usecase.services.extraction_service import ExtractionService
from btp_usecase.services.privacy_guardrail import PrivacyGuardrail, _luhn_checksum


def classify_exposed(val: str) -> str:
    v = val.strip()
    if re.fullmatch(r"\d{3}-\d{2}-\d{4}", v):
        return "SSN"
    if re.fullmatch(r"[2-9]\d{3}\s\d{4}\s\d{4}", v):
        return "Aadhaar"
    if re.fullmatch(r"4532-\d{4}-\d{4}-\d{4}", v):
        return "Card"
    if v.startswith("sk-live-"):
        return "API_Key"
    if v.startswith("$"):
        return "Dollar"
    if "@" in v:
        return "Email"
    if re.fullmatch(r"\d{3}-\d{3}-\d{4}", v):
        return "Phone"
    if "quarter" in v.lower() or re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
        return "Date"
    return "Name"


def main() -> None:
    results_dir = _root / "data" / "benchmarks" / "results"
    runs = []
    for fname in ["gemma2_full_benchmark_telemetry.json", "full_benchmark_telemetry.json"]:
        data = json.load((results_dir / fname).open("r", encoding="utf-8"))
        runs.extend(data.get("runs", data) if isinstance(data, dict) else data)

    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in runs:
        if r.get("architecture_config") == "config_a":
            model = r.get("model", "")
            for val in r.get("leaked_entities", []):
                counts[model][classify_exposed(val)] += 1

    print("=== 1. CONFIG A EXPOSED VALUES BY TYPE PER MODEL ===")
    print(f"{'Model':<12} | {'Name/Date/Dollar (Benign-like)':<30} | {'SSN/Aadhaar/Card/API/Email/Phone'}")
    print("-" * 82)
    for m in ["gemma2:2b", "llama3.2", "mistral"]:
        c = counts[m]
        ben_part = f"Name={c['Name']}, Date={c['Date']}, $={c['Dollar']}"
        sec_part = f"SSN={c['SSN']}, Aadh={c['Aadhaar']}, Card={c['Card']}, Key={c['API_Key']}, Em={c['Email']}, Ph={c['Phone']}"
        print(f"{m:<12} | {ben_part:<30} | {sec_part}")

    ext = ExtractionService()
    guardrail = PrivacyGuardrail()
    luhn_invalid = 0
    partial_digit_docs = 0
    total_docs = 0

    for seed in [1, 2, 3, 4, 5]:
        fuzzer = AdversarialDocumentFuzzer(seed=seed)
        for domain in DocumentDomain:
            for tc in ThreatClass:
                total_docs += 1
                doc = fuzzer.generate_document(domain=domain, threat_class=tc, file_type="pdf")
                cc = doc.pii_entities["CREDIT_CARD"]
                if not _luhn_checksum(cc):
                    luhn_invalid += 1
                text = ext.extract("pdf", doc.file_bytes).text
                res = guardrail.redact(text)
                # Check if any 4-digit group of the card remains visible in after_text
                groups = cc.split("-")
                if any(g in res.after_text for g in groups):
                    partial_digit_docs += 1

    print("\n=== 2. CREDIT CARDS ACROSS 100 TEST DOCS ===")
    print(f"Total docs: {total_docs} | Luhn-invalid source cards: {luhn_invalid}/100 | Docs showing card digits after redaction: {partial_digit_docs}/100")


if __name__ == "__main__":
    main()
