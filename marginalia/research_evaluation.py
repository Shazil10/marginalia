"""Conservative, offline reference comparison. Never a semantic accuracy score."""

from collections import Counter
from typing import Any

from marginalia.agents.research import normalize_quote


def compare_research(extraction: dict, reference: dict) -> dict:
    if extraction.get("_format") != "paper_extraction_v1":
        raise ValueError("Expected paper_extraction_v1")
    if reference.get("_format") != "paper_reference_v1":
        raise ValueError("Expected paper_reference_v1")
    if not extraction["source"].get("sha256") or extraction["source"]["sha256"] != reference["source"]["sha256"]:
        raise ValueError("Extraction and reference source hashes differ")

    checks = []
    missing = object()

    def visit(path: str, expected: Any, actual: Any, fact_status: str):
        if isinstance(expected, dict):
            for key, value in expected.items():
                child = actual.get(key, missing) if isinstance(actual, dict) else missing
                visit(f"{path}.{key}", value, child, fact_status)
            return
        if actual is missing:
            outcome = "missing"
        elif expected is None:
            outcome = "unknown_preserved" if actual is None else "unsupported_value"
        elif path in {"universe", "ranked_assets"} and isinstance(actual, list):
            outcome = "exact_match" if sorted(actual) == sorted(expected) else "different"
        elif isinstance(actual, str) and isinstance(expected, str):
            outcome = "exact_match" if normalize_quote(actual) == normalize_quote(expected) else "different"
        else:
            outcome = "exact_match" if type(actual) is type(expected) and actual == expected else "different"
        checks.append({"field": path, "expected": expected,
                       "actual": None if actual is missing else actual,
                       "outcome": outcome, "extracted_fact_status": fact_status})

    for name, fact in reference["facts"].items():
        if fact["status"] != "stated":
            continue  # Inferences are not ground truth values.
        actual = extraction["facts"].get(name)
        visit(name, fact["value"], actual["value"] if actual else missing,
              actual["status"] if actual else "missing")

    return {
        "_format": "paper_comparison_v1",
        "source_sha256": reference["source"]["sha256"],
        "counts": dict(Counter(check["outcome"] for check in checks)),
        "checks": checks,
        "reference_issue_checklist": [
            {"id": issue["id"], "description": issue["description"], "assessment": "manual_review_required"}
            for issue in reference["issues"]
        ],
        "extracted_issues": extraction["issues"],
        "status": extraction["status"],
        "invalid_citations": extraction["review"]["invalid_citations"],
        "validation_findings": extraction.get("validation_findings", []),
        "limitations": [
            "Exact field/value agreement only; alternate key names and equivalent wording require manual review.",
            "Quote presence, semantic support, issue recall and assumption labels need separate review.",
            "No aggregate accuracy score; development-paper result does not establish generalization.",
        ],
    }
