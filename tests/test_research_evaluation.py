"""Comparison must not reward invented constants or hide missing fields."""

import pytest

from marginalia.research_evaluation import compare_research


def pair(actual):
    reference = {"_format": "paper_reference_v1", "source": {"sha256": "same"},
                 "facts": {"rule": {"status": "stated", "value": {"count": 5, "weight": None}}},
                 "issues": []}
    extraction = {"_format": "paper_extraction_v1", "source": {"sha256": "same"},
                  "facts": {"rule": {"status": "stated", "value": actual}},
                  "issues": [], "status": "blocked", "review": {"invalid_citations": 0}}
    return extraction, reference


def test_invented_constant_and_wrong_selection_are_not_matches():
    result = compare_research(*pair({"count": 3, "weight": 0.5}))
    assert result["counts"] == {"different": 1, "unsupported_value": 1}


def test_missing_fields_differ_from_honest_nulls():
    assert compare_research(*pair({"count": 5}))["counts"] == {"exact_match": 1, "missing": 1}
    assert compare_research(*pair({"count": 5, "weight": None}))["counts"] == {
        "exact_match": 1, "unknown_preserved": 1,
    }


def test_rejects_reference_from_different_pdf():
    extraction, reference = pair({})
    extraction["source"]["sha256"] = "different"
    with pytest.raises(ValueError, match="source hashes differ"):
        compare_research(extraction, reference)
