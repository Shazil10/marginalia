# Marginalia — plan and workstreams

Three of us are building this together. This file explains what we're building
and splits the work so all three can move in parallel without waiting on each
other (a few short handoffs are fine).

## The problem we're solving

- Thousands of trading-strategy papers are published every year, each claiming "this works."
- Checking whether a paper is actually true takes a skilled quant days, and papers usually hide key details (timing, universe, costs, data).
- AI can now write a backtest in minutes, but the output usually *looks* convincing while secretly using future data, the wrong stocks, or rules the paper never stated.
- **A pretty backtest is easy. A trustworthy one is hard. We build the thing that proves whether it's trustworthy.**

## How we're solving it

- You give Marginalia a paper. It reads the paper, extracts the exact rules with citations, and runs a real backtest.
- The AI only *interprets* the paper. Tested, deterministic code does the actual math, so the numbers are reliable, not made up by a chatbot.
- A router agent first decides which known strategy family the paper fits, and honestly says "none fit" instead of forcing a wrong answer.
- Every rule links back to the paper; assumptions and unknowns are labeled, never silently filled in.

## What we've done so far

- A deterministic backtest engine covering 6 strategy families, with no look-ahead (decisions use only data available at the time).
- Validated strategy spec (Pydantic), cached market data, performance metrics, and basic position sizing.
- AI agents: read a PDF, route it to a strategy family, extract the rules, and turn a user's goals into a risk profile.
- Everything wired together: a LangGraph pipeline, a FastAPI service, and a CLI.
- **91 automated tests** passing (offline, mocked LLM + synthetic/cached data), plus a proven live run on real papers via the Nebius models.
- Clean, single-project repo synced to GitHub with CI.

## What's still missing (the road to the dream)

The dream: Marginalia reliably tells you which published strategies are real,
runs the survivors as a paper fund, and becomes a product people pay for. To get
there:

**Trust the result (core product)**
- Second, independent backtest engine that re-implements each strategy; compare the two trade-by-trade (agreement is the real evidence).
- Point-in-time data: historical index membership, delistings, corporate actions, so old tests never use information that didn't exist yet.
- Deeper accounting: cash, shares, fees, splits/dividends, fills, warm-up, exact order/signal timing — all verified on hand-calculated cases.
- Robustness and bias checks: nearby parameters, other time periods, realistic costs, multiple-trial / overfitting detection, "is it just market beta?" checks.
- A scorecard: separate pass / fail / unknown for each question (fidelity, data, no look-ahead, replication, engine agreement, robustness, economic sense).
- A registry: store every paper's result — verified, rejected, blocked, or failed — with evidence, versions, and full audit trail. Failures are kept and explained.

**Read papers better**
- Full-document reading (equations, tables, appendices) instead of truncating long papers.
- Source library: store each paper's URL, version, hash; detect duplicates.
- Measure extraction accuracy on a fixed paper set; make the AI abstain when unsure.
- Expand the template library (more strategy families) with a safe path for proposing new ones.

**Prove it at scale**
- A frozen 20-paper benchmark where every case is verified, rejected, or explicitly blocked (the credibility milestone).
- Known-bug tests: inject mistakes and confirm the system catches them.
- Reliability: retry/resume jobs, cap model costs, isolate any generated code, keep immutable run artifacts.

**Turn it into a fund and a product**
- Portfolio construction from approved strategies with risk limits.
- Alpaca **paper** trading; compare live behavior vs backtest; feed lessons back into research.
- Automatic discovery of new papers.
- A clean report UI / dashboard that a fund or analyst would actually read.
- Packaging and go-to-market: API or product for small funds, RIAs, family offices, and indie quants; pricing; design partners.
- Much later, and only after ~a year of real paper-trading track record: a decision about real capital.

---

# Workstreams

Three roles. We assign names on the call. Each role can make progress on its own;
the few hard dependencies are called out under "Depends on / hands off."

The shared contract that lets us work in parallel is the **StrategySpec** (the
structured, cited description of a strategy). Person A produces it, Person B
consumes it, Person C measures and presents it. As long as the spec format is
agreed, all three can work at once against examples and mocks.

## Person 1 — Research & extraction (turn papers into cited specs)

Owns: reading papers and producing a faithful, cited `StrategySpec`.

- Read a paper fully (equations, tables, appendices); mark unreadable/missing parts.
- Write the exact rules: signals, universe, rebalance, parameters, entry/exit — with a page/quote/equation for each.
- Clearly separate quoted facts vs assumptions vs unknowns; never invent parameters.
- Improve the extraction agent + router so they map papers to the right strategy family and abstain when unsure.
- Improve PDF reading so long papers aren't truncated; build the source library (URL, version, hash, duplicate detection).
- Build an extraction-accuracy test set: measure missing rules, wrong formulas, bad citations (keep answers hidden from tuning).
- Can start immediately on: `marginalia/agents/`, `marginalia/ingest/`, the PDFs in `data/papers/`.
- Depends on / hands off: delivers specs to Person 2; asks Person 3 whether required data exists before committing to a paper.

## Person 2 — Engine & verification (run strategies correctly, twice)

Owns: turning a spec into a correct backtest, and the independent second engine.

- Harden the deterministic engine's accounting: cash, shares, fees, splits/dividends, fills, warm-up, exact timing.
- Build correctness tests on tiny hand-calculated cases where the right answer is known.
- Build the **independent second implementation** and compare it to the primary trade-by-trade (kept blind to the primary's code/results until comparison).
- Define and enforce comparison tolerances; classify any divergence (invalid spec, missing data, engine mismatch, etc.).
- Add robustness/bias checks: parameter sensitivity, other periods, realistic costs, overfitting detection, beta/exposure checks.
- Can start immediately on: `marginalia/engine/`, `marginalia/data/`, `tests/`, using hand-written specs and tiny datasets (no need to wait for real papers).
- Depends on / hands off: consumes specs from Person 1; gives run results + comparisons to Person 3.

## Person 3 — Data, evaluation & product surface (prove it and show it)

Owns: trustworthy data, the scorecard/registry, and how results are presented.

- Supply point-in-time data: historical index membership, delistings, corporate actions, availability timestamps.
- Build the **scorecard** (pass / fail / unknown per question) and the **registry** (every result stored with evidence, versions, audit trail).
- Build the reproducible run record: logs, data hashes, model/prompt versions, retries, engine versions.
- Assemble and freeze the 20-paper benchmark; run known-bug injection tests to measure how often we catch mistakes.
- Build the report UI / API surface a fund or analyst would actually use; start shaping packaging and first design-partner conversations.
- Can start immediately on: data adapters in `marginalia/data/`, the API in `marginalia/api/`, and a standalone scorecard/registry module + schema.
- Depends on / hands off: needs run results from Person 2 to fill the scorecard; needs the spec format from Person 1 to display provenance.

## How the three fit together

```mermaid
flowchart LR
    P1[Person 1\npaper to cited spec] --> SPEC[(StrategySpec\nshared contract)]
    SPEC --> P2[Person 2\nprimary + independent engines]
    P3DATA[Person 3\npoint-in-time data] --> P2
    P2 --> P3[Person 3\nscorecard + registry + report]
    SPEC --> P3
    P3 -. fidelity questions .-> P1
```

- Agree the spec format early; after that, all three work in parallel.
- Person 2 and Person 3 don't wait on real papers — they use hand-written specs and small known-answer datasets until Person 1's specs arrive.
- Two engines agreeing is evidence, not proof: Person 1's source review still matters, because both engines can faithfully run a wrongly-extracted rule.

## Working agreement (branches & merges)

- `main` is the reviewed baseline. Everyone works on their own branch and opens a pull request into `main`.
- PRs must pass the `core-tests` CI check and have review threads resolved before merge.
- Keep changes to the shared spec format small and announced, since all three depend on it.
- Sync your branch with main regularly:

```bash
git fetch origin
git switch <your-branch>
git merge origin/main
```

## Explicitly deferred

Real money, portfolio/brokerage operations at scale, broad asset coverage,
daily large-scale paper discovery, polished production UI, and automatic strategy
mutation all come **after** the verification milestone, reusing proven parts.
