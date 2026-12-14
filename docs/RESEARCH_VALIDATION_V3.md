# Claim checks and second-paper evaluation

Completed 2026-12-13. New checks run after extraction/source review. They preserve
model output and add `validation_findings`; any finding blocks execution
readiness. They are conservative review checks, not a general semantic verifier.

## Added checks

- Claimed execution/fill price without cited trade action tied to price convention.
- Indicator recurrence expressed as frequency/name instead of mathematical update.
- Generic smoothing wording presented as an implementable method.
- Higher favorable numeric ranks versus lowest-rank selection in source prose.
- Conflicting low/high definitions for lower band across source passages.
- Contradiction claim lacking evidence for both sides.

First three checks inspect structured fields/citations. Rank/band checks scan
complete source pages, so omitted model issues can still be detected. Source
matches include exact snippets and original PDF page numbers. Patterns recognize
known wording families; paraphrases, different field names, explicit negation,
and different strategy contexts may evade checks or cause false positives.
No finding silently changes rule, parameter or formula. Absence of findings never
establishes semantic correctness; every report remains review-required or blocked.

On frozen Giordano v2 output, checks found all five previously identified classes:
unsupported fills, vague recurrence, vague smoothing, rank conflict, lower-band
conflict. [Recorded findings](../data/research_runs/giordano-v3-checks.json).
No additional model request was needed for that comparison. These are development
regression checks, not an independent accuracy estimate.

## Frozen second-paper test

Paper: [Leverage for the Long Run](../data/papers/leverage_long_run.pdf), Gayed and
Bilello, 2016. First run through new research extraction workflow. Legacy fixture
already existed but was neither read for this evaluation nor supplied to model;
this is not a claim that model has never seen paper in training.

Extraction/check code frozen before source audit. Focused reference built from
PDF and frozen before live output. Source review included all text pages and
visual inspection of PDF pages 6 and 14, including MA definition/endnotes and
strategy fee/leverage table. No code or prompt tuned against second-paper result.
Hashes checked after run and unchanged.

- [Freeze manifest](../data/research_runs/leverage-v3-freeze.json)
- [Cited reference: 12 facts, 4 issue categories](../tests/fixtures/research_references/leverage_long_run.json)
- [Actual model output](../data/research_runs/leverage-gemini-v3.json)
- [Offline exact-field comparison](../data/research_runs/leverage-comparison-v3.json)

Input: all 18 PDF text pages, 39,885 characters. Model: `gemini-3.5-flash-lite`,
unchanged two-pass extraction/source review. Output: 8 facts, 1 model issue,
17 citations, 15 matching quotes, 2 failed quote checks, 1 automated claim finding.
Final status: **blocked**, `engine_ready=false`.

| Criterion | Source finding | Output assessment |
|---|---|---|
| Risk asset | S&P 500 Index | Correct; no invented SPY ticker |
| Cash | Treasury bills; 3-month bills in timing example | Correct; no invented BIL ticker |
| Signal | Above MA -> leveraged stocks; below MA -> bills | Correct, represented under selection |
| Moving average | Simple MA, primary 200-day variant, total-return closing series | Correct primary rule; shorter tested windows omitted |
| Leverage | Daily reset; 1.25x, 2x, 3x variants | Correct variants and daily reset |
| Costs | Assumed 1% annual leverage fee in LRS section | Correct stated fee; accounting details unresolved |
| Period | October 1928–October 2015 | Correct values; one citation uses wrong PDF page |
| Fill price | Exact price/lag not specified | Incorrectly claims daily close; automated check catches this |
| Missing timing | Unknown precise execution timing | Model lists issue, contradicting its own filled price field |
| Other gaps | Equality/warm-up, detailed cost treatment, actual executable instruments | Not fully captured as issues |
| Source data | Bloomberg gross-dividend index, French Treasury bill data | Provider details omitted |

Citation failures: rebalance quote inserts ellipsis; backtest cites Table 8 on
PDF page 13 instead of 14. These remain visible; validation never repairs them
into passing citations.

Exact-field comparison has 2 exact matches, 4 differences, 22 missing paths and
1 unsupported value. Those counts are not extraction accuracy: leverage values
appear under `leverage_factor` rather than reference's `leverage`, and several
otherwise correct concepts use different wording/nested fields. Manual table
above distinguishes actual mistakes from representation mismatch.

## What this establishes

New guard catches same unsupported-fill class on another paper without tuning
against its output. It does not prove broad extraction reliability. Model can
still omit details, produce inconsistent fields/issues, and miscite pages.
Source checks prevent those outputs from being treated as execution approval.

Full offline suite: **159 tests passed**. Includes known-bug injections, clean
controls, cross-page contradictions, and blocked status even when source quote
exists but does not support claimed execution price. These tests measure code
behavior; live paper results measure model behavior separately.

Next substantive improvement: stable typed fields and an explicit coverage
checklist, so missing rules and alternate field names are distinguishable without
manual interpretation. Keep this second-paper result frozen; use another paper
for subsequent generalization checks after changing schema/prompts.
