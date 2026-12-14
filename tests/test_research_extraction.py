"""Research extraction guards: source fidelity, no truncation, no execution."""

import json

import pytest

from marginalia.agents import research
from marginalia.ingest.document import PaperDocument, read_paper_document


QUOTE = "Select the five assets with the lowest total score."


def paper(pages=None):
    return PaperDocument("example.pdf", "test-hash", tuple(pages or [QUOTE + " Rebalance every month."]))


def payload(quote=QUOTE, page=1, status="stated", value=None):
    return {
        "strategy_name": "Example",
        "facts": {"selection": {"value": {"count": 5} if value is None else value,
                                "status": status, "citations": [{"pdf_page": page, "quote": quote}]}},
        "issues": [],
    }


def extract(doc=None, data=None):
    return research.extract_research_document(
        doc or paper(), chat_fn=lambda *_: json.dumps(data or payload()),
    )


def test_valid_quotes_still_require_semantic_review():
    result = extract()
    assert result["status"] == "review_required"
    assert result["template"] is None
    assert result["engine_ready"] is False
    assert result["citation_checks"][0]["quote_found"] is True
    assert result["review"]["semantic_support_verified"] is False


@pytest.mark.parametrize("quote,page", [(QUOTE, 2), ("Select three assets using an SMA trend filter.", 1)])
def test_wrong_page_or_fabricated_quote_blocks(quote, page):
    result = extract(data=payload(quote=quote, page=page))
    assert result["status"] == "blocked"
    assert result["review"]["invalid_citations"] == 1


def test_quote_matching_does_not_erase_formula_signs():
    doc = paper(["Formula states total score equals M + V. " + QUOTE])
    result = extract(doc, payload(quote="total score equals M - V."))
    assert result["review"]["invalid_citations"] == 1


def test_unknown_and_inferred_rules_block():
    data = payload(status="inferred")
    result = extract(data=data)
    assert result["status"] == "blocked"
    assert result["review"]["unresolved_fact_keys"] == ["selection"]
    data["facts"]["selection"] = {"value": None, "status": "unknown", "citations": []}
    assert extract(data=data)["status"] == "blocked"


@pytest.mark.parametrize("mutation", ["no_evidence", "unknown_value", "ready_claim", "template"])
def test_untrusted_output_cannot_bypass_schema(mutation):
    data = payload()
    if mutation == "no_evidence":
        data["facts"]["selection"]["citations"] = []
    elif mutation == "unknown_value":
        data["facts"]["selection"]["status"] = "unknown"
    else:
        data["engine_ready" if mutation == "ready_claim" else "template"] = True
    with pytest.raises(research.ResearchExtractionError):
        extract(data=data)


def test_all_pages_reach_prompt_including_late_appendix():
    doc = paper(["x" * 40000, "Appendix: " + QUOTE])

    def chat(system, user):
        assert "[PDF PAGE 2]" in user
        assert user.endswith(QUOTE)
        assert user.count("x") >= 40000
        assert "paper_reference_v1" not in system + user
        return json.dumps(payload(page=2))

    report = research.extract_research_document(doc, chat_fn=chat)
    assert not report["source"]["truncated"]
    assert report["citation_checks"][0]["quote_found"]


def test_oversize_document_refuses_before_api_call():
    def chat(*args):
        pytest.fail("Oversized document must not call model")
    with pytest.raises(research.ResearchExtractionError, match="Nothing truncated or sent"):
        research.extract_research_document(paper(["x" * 120001]), chat_fn=chat)


def test_empty_page_is_reported_and_blocks():
    report = extract(paper([QUOTE + " More text for minimum length.", ""]))
    assert report["source"]["empty_pages"] == [2]
    assert report["status"] == "blocked"


def test_cut_off_json_is_not_repaired_into_success():
    with pytest.raises(research.ResearchExtractionError):
        research.extract_research_document(paper(), chat_fn=lambda *_: '{"strategy_name":"Example"')


def test_nested_null_blocks_even_without_model_issue():
    report = extract(data=payload(value={"count": None}))
    assert report["status"] == "blocked"


def test_real_quote_with_unsupported_price_claim_still_blocks():
    quote = "The database contains daily closing prices for each instrument."
    result = extract(paper([quote]), payload(quote=quote, value={"execution_price": "close"}))
    assert result["review"]["invalid_citations"] == 0
    assert result["issues"] == []
    assert result["status"] == "blocked"
    assert result["validation_findings"][0]["code"] == "fill_price_without_trade_evidence"
    assert result["facts"]["selection"]["value"]["execution_price"] == "close"


def test_review_pass_can_replace_unsupported_value_with_unknown():
    draft = payload(value={"count": 5, "fill_price": "close"})
    corrected = payload(value={"count": 5, "fill_price": None})
    calls = []

    def chat(system, user):
        calls.append(user)
        return json.dumps(draft if len(calls) == 1 else corrected)

    result = research.extract_research_document(paper(), chat_fn=chat)
    assert len(calls) == 2
    assert "FULL SOURCE" in calls[1] and QUOTE in calls[1]
    assert result["facts"]["selection"]["value"]["fill_price"] is None
    assert json.loads(result["draft_response"])["facts"]["selection"]["value"]["fill_price"] == "close"
    assert result["status"] == "blocked"


def test_research_report_is_rejected_by_engine_spec():
    from marginalia.engine.spec import StrategySpec, SpecValidationError
    with pytest.raises(SpecValidationError):
        StrategySpec.from_llm_dict(extract())


def test_giordano_ingest_retains_formula_page_and_all_pages():
    doc = read_paper_document("data/papers/2018_dowaward-giordano.pdf")
    assert len(doc.pages) == 24
    assert "TOTAL RANK" in doc.pages[15]
    assert "[PDF PAGE 24]" in doc.prompt_text()


def test_extract_cli_writes_research_report(tmp_path, monkeypatch):
    from marginalia.cli import main
    monkeypatch.setattr(research, "extract_research_pdf", lambda _: extract())
    path = tmp_path / "nested" / "result.json"
    assert main(["extract", "--pdf", "example.pdf", "--out", str(path)]) == 0
    result = json.loads(path.read_text())
    assert result["_format"] == "paper_extraction_v1"
    assert result["engine_ready"] is False


def test_extract_cli_preserves_failure_without_success_report(tmp_path, monkeypatch):
    from marginalia.cli import main

    def fail(_):
        raise research.ResearchExtractionError("Invalid JSON", "{unfinished")

    monkeypatch.setattr(research, "extract_research_pdf", fail)
    output = tmp_path / "result.json"
    assert main(["extract", "--pdf", "example.pdf", "--out", str(output)]) == 1
    assert not output.exists()
    assert json.loads(output.with_suffix(".failed.json").read_text())["raw_response"] == "{unfinished"
