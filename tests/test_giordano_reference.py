"""Check source provenance and reject the historical forced-template answer."""

import hashlib
import json
import re
from pathlib import Path

import pytest
from PyPDF2 import PdfReader

from marginalia.engine.spec import StrategySpec
from tests.test_extraction_accuracy import MOCK_RESPONSES, score_spec

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "tests/fixtures/gold_specs/2018_dowaward-giordano.json"


def normalize(text):
    return re.sub(r"[^a-z0-9]", "", text.lower())


def test_reference_quotes_match_named_source_pages():
    ref = json.loads(REFERENCE.read_text())
    pdf = ROOT / ref["_paper"]
    assert hashlib.sha256(pdf.read_bytes()).hexdigest() == ref["source"]["sha256"]
    pages = PdfReader(str(pdf)).pages
    assert len(pages) == ref["source"]["pdf_pages"]
    for item in [*ref["facts"].values(), *ref["issues"]]:
        assert item["citations"]
        for cite in item["citations"]:
            assert cite["pdf_page"] == cite["printed_page"] + 1
            text = pages[cite["pdf_page"] - 1].extract_text()
            assert normalize(cite["quote"]) in normalize(text), cite


def test_historic_approximation_cannot_receive_passing_template_score():
    ref = json.loads(REFERENCE.read_text())
    old = StrategySpec.from_llm_dict(json.loads(MOCK_RESPONSES["giordano"]))
    with pytest.raises(ValueError, match="template scoring is invalid"):
        score_spec(old, ref)
    assert ref["template"] is None
    assert ref["engine_ready"] is False
    assert ref["status"] == "blocked"
    assert ref["facts"]["selection"]["value"]["count"] != old.int_param("top_n")
    assert ref["safe_asset"] != old.safe_asset


def test_live_scorer_does_not_call_model_for_blocked_reference(monkeypatch, capsys):
    from scripts import score_extraction_live

    def unexpected(*args, **kwargs):
        pytest.fail("Blocked reference must not enter forced-template extraction")

    monkeypatch.setattr(score_extraction_live, "extract_spec", unexpected)
    assert score_extraction_live.run_live_score("giordano") == {}
    assert "BLOCKED" in capsys.readouterr().out
