# Giordano 2018 — source audit

Status: **extraction reference complete; faithful replication blocked**.
Reviewed 2026-12-13. Source: [repository PDF](../data/papers/2018_dowaward-giordano.pdf).
Machine-readable reference: [2018_dowaward-giordano.json](../tests/fixtures/gold_specs/2018_dowaward-giordano.json).

This is a source-based reference for Person 1 and a requirements handoff to
Person 2. It is not an executable StrategySpec or a verified backtest. No existing
template faithfully expresses this paper. Source review used full PDF text and
visual checks of strategy sections, formula, tables and ranking/allocation
figures. No author clarification or independent replication has been obtained.

Page references below use **printed page numbers**. PDF viewer page = printed
page + 1. Reference JSON includes both, source SHA-256, and supporting quotes.
No authoritative source URL has been established; JSON leaves URL null.

## Rules supported by paper

| Component | Source-supported description | Printed page |
|---|---|---|
| Universe | VV, IJH, IJR, EFA, EEM, RWR, DBC, VAW, AGG, TIP, IGOV, SHY | 8, Table 1 |
| Cash | SHY; excluded from ranking, leaving 11 ranked ETFs | 11 |
| Momentum M | Four-month rate of change on daily returns; no fixed trading-day conversion supplied | 5, 11 |
| Volatility V | Proprietary modified GARCH, daily OHLC, lambda 0.94 (superscript 3 is endnote marker); 10-day smoothed version | 9, 11 |
| Correlation C | Four-month average relative correlations across ETF daily returns | 6, 11 |
| ATR bands | ATR(42) + highest close(63); lower band printed as ATR(42) + highest low(105) | 6 |
| Trend T | High above upper band: +2 next session. Low below lower band: -2 next session. Contribution to rank, not standalone trade/short instruction | 10 |
| Ranks | 1–11; momentum ascending, volatility/correlation descending in prose; numeric orientation unresolved | 11–14 |
| Total score | `(wM*Rank(M)+wV*Rank(V)+wC*Rank(C)-T)+M/x` | 15 |
| Selection | Five ETFs with lowest total score as printed | 15 |
| Eligibility | Selected ETF retained only with positive M; otherwise its allocation replaced by cash. No instruction to refill with next-ranked ETF | 15 |
| All cash | All five selected ETFs with negative M produce 100% cash | 15 |
| Timing | Daily indicators; last session of month sets following month's allocation | 11, 16 |
| Observed weights | 2017-11-28 snapshot: VV, IJH, EFA, DBC, VAW each 20%; remaining ETFs zero | 17, Table 2 |
| Data/results | Yahoo! Finance end-of-day data, interpolated histories; USD; July 2004–November 2017; fees excluded | 16 |
| Comparators | Salient Risk Parity Index (10% volatility target), Core 7Twelve, SPDR S&P 500 ETF | 16 |

Twenty-percent slots across all months are an **inference**, supported by Table 2
and allocation plots, not a fully specified general weighting algorithm. Core
7Twelve's equal 8.33% weights must not be mistaken for RAAM's active weights.
The benchmark's 10% volatility target is not an explicit RAAM target.

## Contradictions and missing details

1. **Rank direction:** prose associates higher ranks with stronger momentum and
   lower volatility/correlation, yet score adds weighted ranks and selects lowest
   totals. Figures 12/14/16 appear to use different numeric ordering. Preserve
   stated formula and prose; do not silently reverse either. Coefficient signs
   are also missing.
2. **Lower ATR band:** page 6 says highest low over 105 periods; page 10 describes
   session highs. Neither convention is confirmed. Addition of ATR is explicitly
   stated; do not replace with subtraction because that seems more conventional.
3. **Score constants:** wM, wV, wC and x are defined but no numerical values found
   in supplied PDF. Momentum units/scaling and remaining ties need clarification.
4. **Volatility formula:** no full recurrence, initialization, OHLC transformation,
   or smoothing method. Lambda and GARCH label alone do not specify algorithm.
5. **Indicator conventions:** exact month boundaries, return definition, correlation
   estimator/averaging set (self/cash inclusion), missing-data handling, ATR
   smoothing and warm-up not fully specified.
6. **ATR state/timing:** next-session update stated; band lag, initialization,
   simultaneous crossing priority and explicit state persistence unstated.
7. **General weights:** equal 20% slots plausible but require confirmation. Positive
   momentum condition implies zero momentum fails eligibility; no separate zero
   example is provided.
8. **Execution and history:** fill price, adjustment policy, interpolated source
   series and splice rules absent. Exact historical reproduction needs them.

These are reasons to block replication, not evidence that paper's claimed
performance is false. Author code, spreadsheets or clarification may settle them.
Any experimental choices made before then must be labeled assumptions and must
not receive a faithful-replication label.

## Reference correction and evaluation boundary

Previous fixture incorrectly specified top 3, 126 trading days, 200-day SMA,
BIL, and substitute ETFs. Replaced with `paper_reference_v1`: source facts,
citations, explicit nulls, inferred weights and unresolved issues; `template=null`,
`expected_route=unsupported`, `engine_ready=false`, `status=blocked`.

Historical mock is retained only as a negative regression example. Legacy scoring
rejects this reference instead of rewarding an approximate template. Live scorer
reports Giordano blocked, makes no extraction request for it, and explicitly
excludes it from averages. Other four fixtures remain unaudited; their scores
must not be presented as verified extraction accuracy.

New `extract` CLI path emits template-independent `paper_extraction_v1` reports;
see [research extraction workflow](RESEARCH_EXTRACTION.md). Existing `paper`
command remains legacy template/backtest path. Neither research output nor
reference should be sent directly to current engine. Giordano live extraction
remains blocked after evaluation; schema success does not establish fidelity.

Visual correction during model evaluation: lambda is **0.94**. Superscript **3**
after value points to endnote 3 (RiskMetrics). Flattened PDF text joins them as
`0.943`; initial audit misread this. Reference value corrected after zoomed
page inspection and checking text span size/baseline. Source quote deliberately
retains flattened text, with locator explaining typography.

## Handoff

- Person 1: implement generic cited extraction output; distinguish stated,
  inferred, missing and contradictory rules. Evaluate unknown detection alongside
  correct values. Do not include reference answers in extraction prompts.
- Person 2: review reusable operations and contract: ROC, volatility estimator,
  pairwise correlation aggregation, ATR/bands, lagged state, ranks, score
  composition, five-item selection, cash replacement and scheduled weights.
- Person 3: check OHLC/adjustment history and historical proxy availability;
  preserve blocked status in registry until data and source issues are settled.

## Local model connection

`LLM_PROVIDER=gemini`, `GEMINI_MODEL=gemini-3.5-flash-lite`, and
`GEMINI_API_KEY` are stored in ignored `.env`. Key is not part of this document.
Both FAST and POWER select same Gemini model. Validation failures stop; no
automatic escalation to Nebius or a different model. Existing Nebius setup
remains available only through explicit provider selection.

Live ping returned `pong`; structured JSON smoke check returned expected object.
Google lists this model's standard text input/output on free tier:
[pricing](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite).
No billing configuration was changed. Free-tier eligibility and quotas remain
Google account settings; successful generation does not independently prove
account billing tier. Model availability check alone was insufficient: older
2.5 Flash-Lite appeared in model list but generation rejected it for new users.
