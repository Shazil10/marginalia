# Repository cleanup

The project is `marginalia/`. Earlier prototypes and a separate research
snapshot were removed so the repository contains only the active product.

## Removed (Nov 2026)

- **`agents/`** — pre-`marginalia` paper-to-code prototype and the sentiment
  agent (`agents/sentiment/`). Superseded by `marginalia/agents/` and the
  deterministic engine. Sentiment is not part of the product.
- **`utils/llm_client.py`** — old OpenRouter client, replaced by
  `marginalia/llm.py` (Nebius Token Factory).
- **`experiments/quantbros/`** — separate experimental blueprint/critic/codegen
  research snapshot; not imported by `marginalia/` or the tests.
- **`frontend/`, `web/`** — early UI prototypes, not the product.
- **Root sentiment scripts** — `build_sentiment_input.py`,
  `run_finbert_sentiment.py`, `run_social_ingest.py`.
- **`spec.md`** — the original "QuantAgent" build proposal; the product and plan
  now live in `README.md` and `docs/`.
- **`docs/sentiment-agent.md`** — documented the removed sentiment agent.
- macOS `" 2"` duplicate files and `.DS_Store` artifacts.
- The stale `elbionredenica/agentic-quant` git remote.

## Moved

- Source research PDFs: `agents/strategy_extraction/*.pdf` → **`data/papers/`**.
  These are used by the paper pipeline and the live tests.

## Dependencies

- `requirements.txt` is now the single, Marginalia-only dependency list;
  `requirements.lock` is the pinned resolution. The old `requirements-core.*`
  pair and the legacy (sentiment/alpaca/torch/quantstats) requirements are gone.

Everything removed remains recoverable from git history. Nothing in the active
tree depends on the deleted paths.
