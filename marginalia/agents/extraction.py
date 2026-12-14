"""Legacy template extraction: paper text -> validated StrategySpec.

For faithful paper research without forcing a template, use
``marginalia.agents.research.extract_research_pdf`` (CLI: ``extract``).

This is the ONLY place an LLM touches the strategy pipeline. It reads the paper
and emits JSON describing which deterministic template to use and with what
parameters. The output is immediately validated against ``StrategySpec``; if the
cheap model produces something invalid, we escalate to the powerful model once.

The LLM never writes executable code — it only fills a constrained schema.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Callable, Optional

from marginalia.engine.spec import StrategySpec, StrategyTemplate, SpecValidationError
from marginalia.utils.json_repair import parse_llm_json
from marginalia import llm

logger = logging.getLogger(__name__)

# Max chars of paper text sent to the LLM. Full text is read (up to 40k) but
# only this budget goes into the prompt to avoid overwhelming the model.
EXTRACTION_TEXT_BUDGET = 15_000


class ExtractionError(RuntimeError):
    pass


_TEMPLATE_GUIDE = "\n".join(f"  - {t.value}" for t in StrategyTemplate)

SYSTEM_PROMPT = f"""You are a quantitative analyst. Read the academic trading-strategy paper text and map it to ONE deterministic strategy template that our engine can execute. You do NOT write code. You only output JSON.

Choose exactly one template from this list (use the value verbatim):
{_TEMPLATE_GUIDE}

Template meanings:
  - buy_and_hold: passively hold the universe, equal weight.
  - time_series_momentum: hold each asset only while it is above its own moving average and has positive trailing return; else cash. Params: lookback, sma_window.
  - cross_sectional_momentum: rank the universe by trailing return, hold the top N equally. Params: lookback, top_n.
  - dual_momentum: hold the single best asset by trailing return, but only if its return is positive; otherwise hold the safe asset. Params: lookback.
  - mean_reversion_rsi: buy an asset when its RSI is oversold, sell when overbought. Params: rsi_window, oversold, overbought.
  - sector_rotation: rotate into the top N momentum assets that are also above a long trend SMA; park the rest in the safe asset. Params: lookback, top_n, trend_sma.

Return ONLY valid JSON (no markdown, no prose) with these keys:
{{
  "strategy_name": "short descriptive name",
  "template": "<one template value>",
  "universe": ["TICKER", ...],
  "benchmark": "SPY",
  "safe_asset": "BIL",
  "rebalance": "daily|weekly|monthly|quarterly",
  "parameters": {{ "lookback": 126, ... }},
  "parameter_ranges": {{ "lookback": [63,126,252] }},
  "source_paper": "author + year",
  "strategy_type": "momentum|mean_reversion|factor|trend_following|other",
  "notes": "one sentence on the core logic",

  "evidence": {{
    "template": "verbatim quote from paper supporting template choice",
    "universe": "quote or section where assets/tickers are discussed",
    "lookback": "quote stating the lookback period",
    "rebalance": "quote stating rebalance frequency"
  }},
  "field_confidence": {{
    "template": 0.9,
    "universe": 0.7,
    "lookback": 0.8
  }},
  "assumptions": ["things you inferred that the paper did not state explicitly"],
  "unknowns": ["information the paper should have stated but did not"],
  "overall_confidence": 0.0
}}

Rules:
- universe MUST contain real tickers. Never leave it empty or use placeholders.
- Only include parameter names relevant to the chosen template.
- Keep parameter_ranges small (<= 4 values each).
- For EVERY non-default field, include a short verbatim quote in "evidence". If you cannot find a quote, put the field name in "unknowns" and use a labeled default.
- Never invent parameters: if the paper does not state a value, put it in "unknowns" and use the template default.
- Be honest with "overall_confidence": 0.8+ means the paper maps cleanly to the template with quoted evidence; 0.4-0.8 means a reasonable but imperfect fit; below 0.4 means the extraction is mostly guesswork.
- Separate quoted facts (evidence) from inferences (assumptions) from gaps (unknowns)."""


def _extract_json(text: str) -> dict:
    """Pull the first JSON object out of an LLM response, with repair."""
    try:
        return parse_llm_json(text)
    except ValueError as exc:
        raise ExtractionError(str(exc)) from exc


def _is_valid_spec_text(text: str) -> bool:
    """Validator used to decide whether to escalate to the powerful model."""
    try:
        data = _extract_json(text)
        StrategySpec.from_llm_dict(data)
        return True
    except (ExtractionError, SpecValidationError):
        return False


def extract_spec(
    paper_text: str,
    *,
    chat_fn: Optional[Callable] = None,
) -> StrategySpec:
    """Extract a validated :class:`StrategySpec` from paper text.

    ``chat_fn`` lets tests inject a fake LLM. By default it uses the FAST tier and
    escalates to POWER if the FAST output fails validation.
    """
    if not paper_text or len(paper_text.strip()) < 50:
        raise ExtractionError("Paper text is empty or too short to extract a strategy")

    # Budget: send at most EXTRACTION_TEXT_BUDGET chars to the model.
    # Full text is preserved upstream for evidence lookups later.
    prompt_text = paper_text[:EXTRACTION_TEXT_BUDGET]
    if len(paper_text) > EXTRACTION_TEXT_BUDGET:
        prompt_text += f"\n\n[... truncated at {EXTRACTION_TEXT_BUDGET} chars; full paper is {len(paper_text)} chars ...]"

    if chat_fn is None:
        raw = llm.chat_with_escalation(
            SYSTEM_PROMPT,
            f"Paper text:\n{prompt_text}",
            validate=_is_valid_spec_text,
            temperature=0.1,
            max_tokens=2048,
        )
    else:
        raw = chat_fn(SYSTEM_PROMPT, f"Paper text:\n{prompt_text}")

    data = _extract_json(raw)
    try:
        spec = StrategySpec.from_llm_dict(data)
    except SpecValidationError as exc:
        raise ExtractionError(f"Model output failed spec validation: {exc}") from exc

    if spec.is_low_confidence:
        logger.warning(
            "Low-confidence extraction (%.2f) for %s — unknowns: %s",
            spec.overall_confidence,
            spec.source_paper,
            spec.unknowns or "(none listed)",
        )
    return spec
