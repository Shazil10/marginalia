"""Extraction accuracy tests against hand-labeled gold specs.

These tests use mocked LLM output (cached from real model runs or hand-crafted)
so they run offline in CI. They measure per-field correctness and citation
coverage, not just JSON parsing.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pytest

from marginalia.agents.extraction import extract_spec
from marginalia.engine.spec import StrategySpec

GOLD_DIR = Path(__file__).parent / "fixtures" / "gold_specs"
PAPERS = {
    "tactical": "tactical.json",
    "giordano": "2018_dowaward-giordano.json",
    "leverage": "leverage_long_run.json",
    "quantmentals": "quantmentals.json",
    "short_term": "short_term.json",
}
# Giordano now has a cited research reference, not a runnable StrategySpec.
# Remaining legacy fixtures have NOT been audited against their source papers.
LEGACY_PAPERS = [name for name in PAPERS if name != "giordano"]


def _load_gold(name: str) -> dict:
    path = GOLD_DIR / PAPERS[name]
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Scoring helpers
# ---------------------------------------------------------------------------

def score_template(extracted: StrategySpec, gold: dict) -> float:
    """1.0 if template matches; 0.5 if it matches an acceptable alternative; 0.0 otherwise."""
    if extracted.template.value == gold["template"]:
        return 1.0
    alts = gold.get("_acceptable_alternatives", {}).get("template", "")
    if extracted.template.value in alts:
        return 0.5
    return 0.0


def score_universe_overlap(extracted: StrategySpec, gold: dict) -> float:
    """Jaccard similarity between extracted and gold universe."""
    ext_set = set(t.upper() for t in extracted.universe)
    gold_set = set(t.upper() for t in gold["universe"])
    if not ext_set and not gold_set:
        return 1.0
    if not ext_set or not gold_set:
        return 0.0
    return len(ext_set & gold_set) / len(ext_set | gold_set)


def score_rebalance(extracted: StrategySpec, gold: dict) -> float:
    """1.0 if exact match, 0.0 otherwise."""
    return 1.0 if extracted.rebalance.value == gold["rebalance"] else 0.0


def score_params(extracted: StrategySpec, gold: dict) -> float:
    """Average closeness of parameters (within 2x counts as partial credit)."""
    gold_params = gold.get("parameters", {})
    if not gold_params:
        return 1.0
    scores = []
    for key, gold_val in gold_params.items():
        ext_val = extracted.parameters.get(key)
        if ext_val is None:
            scores.append(0.0)
            continue
        if gold_val == 0:
            scores.append(1.0 if ext_val == 0 else 0.0)
            continue
        ratio = ext_val / gold_val
        if 0.5 <= ratio <= 2.0:
            # linear credit: 1.0 at exact match, 0.5 at 2x boundary
            scores.append(1.0 - 0.5 * abs(1.0 - ratio))
        else:
            scores.append(0.0)
    return sum(scores) / len(scores) if scores else 1.0


def citation_coverage(extracted: StrategySpec) -> float:
    """Fraction of key fields that have non-empty evidence."""
    key_fields = ["template", "universe", "rebalance"]
    # Also check any parameter keys
    key_fields.extend(extracted.parameters.keys())
    if not key_fields:
        return 0.0
    covered = sum(1 for f in key_fields if extracted.evidence.get(f))
    return covered / len(key_fields)


def score_spec(extracted: StrategySpec, gold: dict) -> Dict[str, float]:
    """Return a per-field score dict."""
    if gold.get("_format") == "paper_reference_v1":
        raise ValueError("Cited paper reference requires rule-level review; template scoring is invalid")
    return {
        "template": score_template(extracted, gold),
        "universe_overlap": score_universe_overlap(extracted, gold),
        "rebalance": score_rebalance(extracted, gold),
        "params": score_params(extracted, gold),
        "citation_coverage": citation_coverage(extracted),
    }


# ---------------------------------------------------------------------------
# Mock LLM responses (one per paper, simulating realistic model output)
# ---------------------------------------------------------------------------

MOCK_RESPONSES = {
    "tactical": json.dumps({
        "strategy_name": "Faber Tactical Asset Allocation",
        "template": "time_series_momentum",
        "universe": ["SPY", "EFA", "BND", "VNQ", "DBC"],
        "benchmark": "SPY",
        "safe_asset": "BIL",
        "rebalance": "monthly",
        "parameters": {"lookback": 200, "sma_window": 200},
        "source_paper": "Faber 2006",
        "strategy_type": "trend_following",
        "notes": "Hold asset above 10-month SMA, else T-bills.",
        "evidence": {
            "template": "simple quantitative method that improves risk-adjusted returns across various asset classes",
            "universe": "five asset classes: US stocks, foreign stocks, bonds, REITs, commodities",
            "sma_window": "10-month simple moving average",
            "rebalance": "monthly basis"
        },
        "field_confidence": {"template": 0.9, "universe": 0.8, "sma_window": 0.95, "rebalance": 0.9},
        "assumptions": ["Exact ETF tickers inferred from asset class descriptions"],
        "unknowns": [],
        "overall_confidence": 0.85
    }),
    # Known-bad historic output, retained ONLY as a negative regression example.
    "giordano": json.dumps({
        "strategy_name": "Ranked Asset Allocation Model",
        "template": "sector_rotation",
        "universe": ["SPY", "EFA", "EEM", "TLT", "IEF", "VNQ", "DBC", "GLD"],
        "benchmark": "SPY",
        "safe_asset": "BIL",
        "rebalance": "monthly",
        "parameters": {"lookback": 126, "top_n": 3, "trend_sma": 200},
        "source_paper": "Giordano 2018",
        "strategy_type": "momentum",
        "notes": "Rank assets by momentum, hold top 3 above SMA, rest in safe asset.",
        "evidence": {
            "template": "allocation of a portfolio designed for passive management can represent the foundation of an actively managed portfolio through a non-discretionary quantitative strategy",
            "universe": "ETFs selected across asset classes",
            "top_n": "top ranked assets allocated equally",
            "rebalance": "monthly rebalance"
        },
        "field_confidence": {"template": 0.85, "universe": 0.7, "top_n": 0.75, "rebalance": 0.85},
        "assumptions": ["Exact number of top assets (3) inferred from common practice"],
        "unknowns": ["Exact lookback period for ranking"],
        "overall_confidence": 0.75
    }),
    "leverage": json.dumps({
        "strategy_name": "Leverage for the Long Run",
        "template": "time_series_momentum",
        "universe": ["SPY"],
        "benchmark": "SPY",
        "safe_asset": "BIL",
        "rebalance": "daily",
        "parameters": {"lookback": 200, "sma_window": 200},
        "source_paper": "Gayed & Bilello 2016",
        "strategy_type": "trend_following",
        "notes": "Leverage when above MA, deleverage to T-bills when below.",
        "evidence": {
            "template": "employs leverage when the market is above its Moving Average and deleverages when below",
            "universe": "broad U.S. equity market",
            "sma_window": "Moving Average",
            "rebalance": "daily observation of MA"
        },
        "field_confidence": {"template": 0.9, "universe": 0.9, "sma_window": 0.8, "rebalance": 0.7},
        "assumptions": ["200-day MA inferred from common practice and paper context"],
        "unknowns": ["Exact leverage ratio (paper tests multiple)"],
        "overall_confidence": 0.80
    }),
    "quantmentals": json.dumps({
        "strategy_name": "Quantamentals RSI Strategy",
        "template": "mean_reversion_rsi",
        "universe": ["SPY", "QQQ", "IWM"],
        "benchmark": "SPY",
        "safe_asset": "BIL",
        "rebalance": "daily",
        "parameters": {"rsi_window": 3, "oversold": 10, "overbought": 70},
        "source_paper": "Cain & Connors 2020",
        "strategy_type": "mean_reversion",
        "notes": "Buy on low RSI, sell on high RSI; fundamental filter on universe.",
        "evidence": {
            "template": "quantitative trading models combining technical and fundamental",
            "rsi_window": "short-period RSI",
            "oversold": "low RSI threshold for entry"
        },
        "field_confidence": {"template": 0.8, "rsi_window": 0.7, "oversold": 0.6},
        "assumptions": ["RSI window of 3 days inferred from Connors RSI methodology"],
        "unknowns": ["Exact fundamental filter criteria", "Exact RSI thresholds"],
        "overall_confidence": 0.65
    }),
    "short_term": json.dumps({
        "strategy_name": "Payment Cycle Reversal",
        "template": "mean_reversion_rsi",
        "universe": ["SPY", "QQQ", "IWM"],
        "benchmark": "SPY",
        "safe_asset": "BIL",
        "rebalance": "monthly",
        "parameters": {"rsi_window": 14, "oversold": 30, "overbought": 70},
        "source_paper": "Graziani 2024",
        "strategy_type": "mean_reversion",
        "notes": "1-month reversal driven by payment cycle friction.",
        "evidence": {
            "template": "aggregate U.S. equity market reverts in one month the non-informational price pressure",
            "rebalance": "one month reversal pattern"
        },
        "field_confidence": {"template": 0.6, "rebalance": 0.8},
        "assumptions": ["RSI used as proxy for reversal signal; paper does not specify RSI directly"],
        "unknowns": ["Paper mechanism does not directly use RSI; template is approximate fit"],
        "overall_confidence": 0.50
    }),
}


def _mock_chat_for(paper_name: str):
    """Return a chat_fn that returns the mock response for a given paper."""
    response = MOCK_RESPONSES[paper_name]
    def _chat(_system, _user):
        return response
    return _chat


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("paper_name", list(PAPERS.keys()))
def test_gold_spec_files_valid(paper_name):
    """Each gold spec file is valid JSON and has required fields."""
    gold = _load_gold(paper_name)
    assert "template" in gold
    assert "universe" in gold
    assert "rebalance" in gold
    assert isinstance(gold["universe"], list)


@pytest.mark.parametrize("paper_name", LEGACY_PAPERS)
def test_mock_extraction_produces_valid_spec(paper_name):
    """Mock LLM output parses into a valid StrategySpec."""
    chat_fn = _mock_chat_for(paper_name)
    spec = extract_spec("A" * 200, chat_fn=chat_fn)
    assert spec.strategy_name
    assert spec.template is not None
    assert len(spec.universe) > 0


@pytest.mark.parametrize("paper_name", LEGACY_PAPERS)
def test_template_match(paper_name):
    """Extracted template matches gold (exact or acceptable alternative)."""
    gold = _load_gold(paper_name)
    chat_fn = _mock_chat_for(paper_name)
    spec = extract_spec("A" * 200, chat_fn=chat_fn)
    s = score_template(spec, gold)
    assert s >= 0.5, f"Template mismatch: extracted={spec.template.value}, gold={gold['template']}"


@pytest.mark.parametrize("paper_name", LEGACY_PAPERS)
def test_universe_overlap(paper_name):
    """Extracted universe has reasonable overlap with gold."""
    gold = _load_gold(paper_name)
    chat_fn = _mock_chat_for(paper_name)
    spec = extract_spec("A" * 200, chat_fn=chat_fn)
    overlap = score_universe_overlap(spec, gold)
    assert overlap >= 0.3, f"Universe overlap too low: {overlap:.2f}"


@pytest.mark.parametrize("paper_name", LEGACY_PAPERS)
def test_citation_coverage(paper_name):
    """Extracted spec has evidence for at least some fields."""
    chat_fn = _mock_chat_for(paper_name)
    spec = extract_spec("A" * 200, chat_fn=chat_fn)
    cov = citation_coverage(spec)
    assert cov > 0.0, "No citation evidence at all"


@pytest.mark.parametrize("paper_name", LEGACY_PAPERS)
def test_overall_score(paper_name):
    """Composite score is above a minimum threshold."""
    gold = _load_gold(paper_name)
    chat_fn = _mock_chat_for(paper_name)
    spec = extract_spec("A" * 200, chat_fn=chat_fn)
    scores = score_spec(spec, gold)
    avg = sum(scores.values()) / len(scores)
    assert avg >= 0.4, f"Overall score too low: {avg:.2f}, breakdown: {scores}"


def test_print_baseline_scores():
    """Not a pass/fail test — prints the baseline scorecard for reference."""
    print("\n=== EXTRACTION ACCURACY BASELINE ===")
    all_scores = {}
    for paper_name in LEGACY_PAPERS:
        gold = _load_gold(paper_name)
        chat_fn = _mock_chat_for(paper_name)
        spec = extract_spec("A" * 200, chat_fn=chat_fn)
        scores = score_spec(spec, gold)
        all_scores[paper_name] = scores
        avg = sum(scores.values()) / len(scores)
        print(f"\n  {paper_name}:")
        for k, v in scores.items():
            print(f"    {k:25s} {v:.2f}")
        print(f"    {'AVERAGE':25s} {avg:.2f}")

    # Grand average
    all_vals = [v for s in all_scores.values() for v in s.values()]
    grand_avg = sum(all_vals) / len(all_vals)
    print(f"\n  GRAND AVERAGE: {grand_avg:.2f}")
    print("=== END BASELINE ===\n")
