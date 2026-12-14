#!/usr/bin/env python3
"""Live extraction accuracy scorer.

NOT run in CI — requires configured model API access and reads actual PDFs.
Scores legacy template fixtures only; cited research references are reported
as blocked and excluded from averages. Legacy fixtures remain unaudited.

Usage:
    python scripts/score_extraction_live.py
    python scripts/score_extraction_live.py --paper tactical
"""

import argparse
import json
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from marginalia.ingest.pdf import extract_pdf_structured
from marginalia.agents.extraction import extract_spec
from tests.test_extraction_accuracy import (
    GOLD_DIR,
    PAPERS,
    score_spec,
    citation_coverage,
)

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "papers"

PAPER_TO_PDF = {
    "tactical": "tactical.pdf",
    "giordano": "2018_dowaward-giordano.pdf",
    "leverage": "leverage_long_run.pdf",
    "quantmentals": "quantmentals.pdf",
    "short_term": "short_term.pdf",
}


def run_live_score(paper_name: str) -> dict:
    pdf_path = DATA_DIR / PAPER_TO_PDF[paper_name]
    gold_path = GOLD_DIR / PAPERS[paper_name]

    with open(gold_path) as f:
        gold = json.load(f)

    print(f"\n--- {paper_name} ({pdf_path.name}) ---")
    if gold.get("_format") == "paper_reference_v1":
        print(f"  BLOCKED: {gold['status']}; {len(gold['issues'])} source issues recorded.")
        print("  Cited reference requires rule-level review; no template score or API call.")
        return {}

    # Extract text
    result = extract_pdf_structured(str(pdf_path))
    print(f"  Ingest: {result.chars} chars, {result.n_pages} pages, backend={result.backend}, truncated={result.truncated}")

    if not result:
        print("  SKIP: could not extract text")
        return {}

    # Run real extraction using configured provider.
    try:
        spec = extract_spec(result.text)
    except Exception as e:
        print(f"  ERROR: {e}")
        return {}

    print(f"  Extracted: template={spec.template.value}, universe={spec.universe}")
    print(f"  Confidence: overall={spec.overall_confidence:.2f}")
    if spec.assumptions:
        print(f"  Assumptions: {spec.assumptions}")
    if spec.unknowns:
        print(f"  Unknowns: {spec.unknowns}")

    scores = score_spec(spec, gold)
    avg = sum(scores.values()) / len(scores)
    for k, v in scores.items():
        print(f"    {k:25s} {v:.2f}")
    print(f"    {'AVERAGE':25s} {avg:.2f}")

    return scores


def main():
    parser = argparse.ArgumentParser(description="Live extraction accuracy scorer")
    parser.add_argument("--paper", choices=list(PAPERS.keys()), help="Score a single paper (default: all)")
    args = parser.parse_args()

    papers = [args.paper] if args.paper else list(PAPERS.keys())

    print("=== LIVE EXTRACTION ACCURACY SCORECARD ===")
    print("Legacy scores measure template fit, NOT verified paper fidelity.")
    all_scores = {}
    for name in papers:
        scores = run_live_score(name)
        if scores:
            all_scores[name] = scores

    if all_scores:
        all_vals = [v for s in all_scores.values() for v in s.values()]
        grand_avg = sum(all_vals) / len(all_vals)
        print(f"\n  GRAND AVERAGE ({len(all_scores)} papers): {grand_avg:.2f}")
    print(f"  Scored: {len(all_scores)} / {len(papers)}; blocked/failed cases excluded.")
    print("=== END ===")


if __name__ == "__main__":
    main()
