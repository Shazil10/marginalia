# Cited research extraction

Latest validation: [v3 claim checks and second-paper results](RESEARCH_VALIDATION_V3.md).
Reports now include `validation_findings` for unsupported-claim and source-conflict
checks. Any finding forces blocked status; these checks do not certify semantics.

Use research extraction to describe paper faithfully without choosing one of
engine's six templates. This produces review material, never trading approval.

```bash
.venv/bin/python -m marginalia.cli extract \
  --pdf data/papers/2018_dowaward-giordano.pdf \
  --out data/research_runs/giordano-gemini-v2.json

.venv/bin/python -m marginalia.cli compare-extraction \
  --extraction data/research_runs/giordano-gemini-v2.json \
  --reference tests/fixtures/gold_specs/2018_dowaward-giordano.json \
  --out data/research_runs/giordano-comparison-v2.json
```

`extract` uses configured provider and model. Gemini is configured locally as
`gemini-3.5-flash-lite`; no provider or model escalation occurs. Extraction and
source review make two logical model calls; transport retries may add requests.
`compare-extraction` is offline and does not send reference answers to model.
Existing `paper` command remains legacy template/backtest workflow.

## Contract

`paper_extraction_v1` contains:

- Source path, PDF SHA-256, page/character counts, empty pages and ingestion method.
- Strategy name and arbitrary named facts with structured values, status
  (`stated`, `inferred`, `unknown`, `conflicting`) and page/quote citations.
- Source issues: missing details, contradictions, inferences needing confirmation.
- Local quote-presence checks, unresolved facts and mandatory review limitations.
- Model/provider, prompt version/hashes, generation settings, initial draft and
  reviewed raw response for tracing changes.
- `template=null`, `engine_ready=false`; status only `blocked` or `review_required`.

Pipeline reads every text-layer page and labels original PDF page numbers.
Papers above 120,000 prompt characters fail before model call; no silent
truncation. Chunking, image/table recognition and OCR are not implemented in this
new path. Blank pages and unseen image-only content require visual review.

First pass extracts facts. Second pass rereads full source alongside draft and
checks for unsupported claims and omissions. Both calls use same model; this is
not independent verification. Strict JSON/schema validation follows each call.
Invalid output produces `.failed.json` diagnostic and nonzero CLI exit status.
Quote checks ignore whitespace/typographic differences but retain formula signs.
A missing quote, unresolved/inferred/null value, source issue or empty page blocks
report. Even a clean report requires human semantic and visual review.

Research schema is intentionally separate from executable `StrategySpec`.
Person 2 can review operations and their connections before agreeing executable
building-block contract. No automatic translation or backtest occurs here.

## Evaluation limits

Comparator requires matching source hashes, compares stated reference facts
at leaf paths, and reports exact matches, differences, missing fields, preserved
unknowns and unsupported values. Inferred reference values are not treated as
truth. Alternate key names and equivalent wording appear as missing/different;
these require manual review. It does not calculate an overall accuracy score.

Quote presence does not prove semantic support. Model can quote a real sentence
about end-of-day data and still incorrectly call it execution price. Issue recall
requires reading reference checklist and model issues. Reference itself remains
reviewable; PDF footnote typography exposed one audit error during this run.

## Giordano live evaluation — 2026-12-13

Artifacts: [extraction](../data/research_runs/giordano-gemini-v2.json),
[comparison](../data/research_runs/giordano-comparison-v2.json).
These contain real model output, not cached mock or hand-corrected output.

All 24 PDF pages / 25,203 text characters supplied to both passes. Final output:
17 facts, 2 model issues, 23 citations; 21 quotes match text layer and 2 fail exact
matching. Status **blocked**, engine readiness false.

| Item | Manual assessment |
|---|---|
| Universe and ranked assets | Correct 12 ETFs; SHY excluded from 11 ranked assets |
| Momentum/correlation window | Correct four months |
| Selection/cash | Correct five lowest-score selections as printed; SHY identified; positive-momentum cash replacement included under selection |
| Total-score formula | Correct expression; four unknown coefficients remain null |
| ATR conditions/timing | Bands and +2/-2 following-session states extracted; lower-band contradiction missed |
| Volatility lambda | Model gives 0.94; visual check confirms. Reference's original 0.943 was footnote contamination and has been corrected |
| Volatility recurrence/smoothing | Wrongly filled with `daily` / `smoothed variant`; neither specifies mathematical method |
| Execution price | Unsupported `end-of-day`; source states data frequency, not fill price |
| General weights | Marked unknown; source snapshot and plausible equal-slot inference not fully captured |
| Source issues | Recognizes missing score constants and general weights; misses rank/lower-band contradictions and other implementation gaps |
| Quote mismatches | Quotes omit footnote markers: lambda note 3 and benchmark note 5. Flagged for review, not automatically labeled fabricated |

Exact comparator: 13 matches, 4 preserved unknowns, 3 unsupported values, 10
differences, 40 missing paths. These are structural counts, not accuracy or a
claim that 40 actual paper rules were omitted. For example cash is expressed as
full fund name plus SHY, and ATR values use alternate nested key names.

Single-pass v1 had 14 facts and 2 issues. Two-pass v2 has more coverage but still
fails fidelity review. Do not claim self-review made extraction trustworthy.
This is development-paper evidence only, not held-out generalization.

## Remaining work

1. Agree typed operation/parameter fields with Person 2; stabilize nested keys
   without forcing strategy templates or assigning defaults.
2. Add explicit semantic checks for unsupported formulas/fills and structured
   issue coverage; evaluate visual PDF handling for tables and footnotes.
3. Compare another available model on same fixed reference and evaluate unseen
   papers. Keep model choice separate from schema/source errors.
4. Resolve paper ambiguities through author material or label experimental
   assumptions before any engine implementation claims fidelity.
