"""Command-line entry point for Marginalia.

Examples
--------
Run a deterministic backtest from a spec JSON file (no LLM, no budget needed):

    python -m marginalia.cli backtest --spec my_spec.json --start 2015-01-01

Extract cited research rules without a backtest (configured model required):

    python -m marginalia.cli extract --pdf paper.pdf --out research.json

Run the legacy template pipeline on a paper PDF:

    python -m marginalia.cli paper --pdf data/papers/2018_dowaward-giordano.pdf

Check configured model connectivity:

    python -m marginalia.cli ping
"""

from __future__ import annotations

import argparse
import json
import sys


def _print_result(result):
    print(json.dumps(result.metrics, indent=2))
    print(f"\noptimized parameters: {result.optimized_parameters}")
    print(f"grid combinations searched: {result.grid_searched}")
    if result.warnings:
        print("warnings:")
        for w in result.warnings:
            print(f"  - {w}")


def cmd_backtest(args) -> int:
    from marginalia.pipeline import backtest_spec_dict

    with open(args.spec) as f:
        spec_dict = json.load(f)
    result = backtest_spec_dict(
        spec_dict, start=args.start, end=args.end,
        cost_bps=args.cost_bps, optimize=not args.no_optimize,
    )
    _print_result(result)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result.to_dict(), f, indent=2)
        print(f"\nfull result -> {args.out}")
    return 0


def cmd_paper(args) -> int:
    from marginalia.pipeline import analyze_paper

    out = analyze_paper(
        args.pdf, start=args.start, end=args.end,
        cost_bps=args.cost_bps, optimize=not args.no_optimize,
    )
    print("Extracted spec:")
    print(json.dumps(json.loads(out.spec.model_dump_json()), indent=2, default=str))
    print("\nBacktest:")
    _print_result(out.backtest)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(out.summary(), f, indent=2)
        print(f"\nsummary -> {args.out}")
    return 0


def cmd_extract(args) -> int:
    from pathlib import Path
    from marginalia.agents.research import extract_research_pdf, ResearchExtractionError

    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        report = extract_research_pdf(args.pdf)
    except ResearchExtractionError as exc:
        failure = output.with_suffix(".failed.json")
        failure.write_text(json.dumps({"status": "failed", "error": str(exc),
                                       "raw_response": exc.raw_response}, indent=2) + "\n")
        print(f"Research extraction failed; details -> {failure}", file=sys.stderr)
        return 1
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Research extraction: {report['status']}; engine_ready=false")
    print(f"Facts: {len(report['facts'])}; issues: {len(report['issues'])}; "
          f"invalid citations: {report['review']['invalid_citations']}")
    print(f"Claim checks needing review: {len(report.get('validation_findings', []))}")
    print(f"Report -> {output}")
    return 0


def cmd_ping(args) -> int:
    from marginalia.llm import ping, ModelTier, LLMError

    for tier in (ModelTier.FAST, ModelTier.POWER):
        try:
            print(f"{tier.value}: {ping(tier)!r}")
        except LLMError as e:
            print(f"{tier.value}: ERROR {e}")
    return 0


def cmd_compare_extraction(args) -> int:
    from pathlib import Path
    from marginalia.research_evaluation import compare_research

    result = compare_research(json.loads(Path(args.extraction).read_text()),
                              json.loads(Path(args.reference).read_text()))
    output = Path(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"Exact reference comparison: {result['counts']}")
    print(f"Manual semantic/issue review required -> {output}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="marginalia", description="Marginalia quant engine")
    sub = p.add_subparsers(dest="command", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--start", default=None)
    common.add_argument("--end", default=None)
    common.add_argument("--cost-bps", type=float, default=1.0, dest="cost_bps")
    common.add_argument("--no-optimize", action="store_true")
    common.add_argument("--out", default=None)

    bt = sub.add_parser("backtest", parents=[common], help="Backtest a spec JSON file")
    bt.add_argument("--spec", required=True)
    bt.set_defaults(func=cmd_backtest)

    pa = sub.add_parser("paper", parents=[common], help="Run legacy template pipeline/backtest on a PDF")
    pa.add_argument("--pdf", required=True)
    pa.set_defaults(func=cmd_paper)

    ex = sub.add_parser("extract", help="Extract cited research rules; no backtest")
    ex.add_argument("--pdf", required=True)
    ex.add_argument("--out", required=True)
    ex.set_defaults(func=cmd_extract)

    co = sub.add_parser("compare-extraction", help="Compare research output to cited reference offline")
    co.add_argument("--extraction", required=True)
    co.add_argument("--reference", required=True)
    co.add_argument("--out", required=True)
    co.set_defaults(func=cmd_compare_extraction)

    pi = sub.add_parser("ping", help="Check configured model connectivity")
    pi.set_defaults(func=cmd_ping)

    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
