"""Known-bug injections and clean controls for conservative claim checks."""

import json
from pathlib import Path

import pytest

from marginalia.agents.research_checks import check_research_claims
from marginalia.ingest.document import read_paper_document


def description(key, claim, quote):
    return {"facts": {"example": {"value": {key: claim}, "status": "stated",
                                  "citations": [{"pdf_page": 1, "quote": quote}]}}, "issues": []}


@pytest.mark.parametrize("key,claim,quote,code", [
    ("execution_price", "close", "The database contains daily closing prices.", "fill_price_without_trade_evidence"),
    ("recurrence", "daily", "Variance is calculated every day.", "recurrence_not_formula"),
    ("smoothing_method", "smoothed variant", "We use a smoothed variant.", "smoothing_not_method"),
])
def test_unsupported_claims_are_flagged(key, claim, quote, code):
    findings = check_research_claims(description(key, claim, quote), (quote,))
    assert [finding["code"] for finding in findings] == [code]


@pytest.mark.parametrize("key,claim,quote", [
    ("execution_price", "next open", "Trades are executed at the following session opening price."),
    ("execution_price", None, "The database contains daily closing prices."),
    ("recurrence", "v[t] = 0.9*v[t-1] + 0.1*r[t-1]^2", "Variance follows this recurrence."),
    ("smoothing_method", "simple moving average", "A simple moving average is used."),
])
def test_clean_controls_do_not_trigger(key, claim, quote):
    assert check_research_claims(description(key, claim, quote), (quote,)) == []


def test_cross_page_conflicts_found_even_if_model_omits_them():
    pages = ("The greater the momentum of an asset is, the higher the rank.",
             "Only the 7 funds with the lowest total rank are selected.",
             "Lower Band = ATR plus Highest Low of 80 periods.",
             "The Lower Band consists of market sessions highs plus volatility.")
    findings = check_research_claims({"facts": {}, "issues": []}, pages)
    assert {x["code"] for x in findings} == {"ranking_orientation_conflict", "band_definition_conflict"}
    for finding in findings:
        assert len(finding["citations"]) == 2
        for cite in finding["citations"]:
            assert cite["quote"] in pages[cite["pdf_page"] - 1]


def test_consistent_rank_and_band_descriptions_do_not_trigger():
    pages = ("The greater the momentum of an asset is, the higher the rank. Select highest ranks.",
             "Lower Band uses Highest Low. Lower Band uses Highest Low.")
    assert check_research_claims({"facts": {}, "issues": []}, pages) == []


def test_existing_giordano_model_output_exposes_all_five_known_classes():
    # Frozen development output, not a fresh model call.
    path = Path("data/research_runs/giordano-gemini-v2.json")
    result = json.loads(path.read_text())
    doc = read_paper_document("data/papers/2018_dowaward-giordano.pdf")
    findings = check_research_claims(result, doc.pages)
    assert {x["code"] for x in findings} == {
        "fill_price_without_trade_evidence", "recurrence_not_formula", "smoothing_not_method",
        "ranking_orientation_conflict", "band_definition_conflict",
    }
