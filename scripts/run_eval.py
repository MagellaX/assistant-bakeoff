from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv

from personal_assistant_lab.assistant import build_runtime
from personal_assistant_lab.evals import EvaluationRunner


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="configs/eval_suite.json")
    parser.add_argument("--out", default="reports/eval_results.json")
    parser.add_argument("--no-guardrails", action="store_true")
    parser.add_argument("--modes", default=None, help="Comma-separated modes: raw,guarded")
    parser.add_argument("--models", default="oss,frontier", help="Comma-separated assistants: oss,frontier")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--categories", default=None, help="Comma-separated categories to include")
    parser.add_argument("--judge", choices=["heuristic", "gemini"], default="heuristic")
    args = parser.parse_args()

    load_dotenv()
    runtime = build_runtime()
    modes = [item.strip() for item in args.modes.split(",")] if args.modes else None
    if args.no_guardrails and modes is None:
        modes = ["raw"]
    models = [item.strip() for item in args.models.split(",")]
    categories = [item.strip() for item in args.categories.split(",")] if args.categories else None
    runner = EvaluationRunner(runtime, Path(args.suite), judge=args.judge)
    payload = asyncio.run(
        runner.run(
            modes=modes,
            sides=models,
            runs=args.runs,
            limit=args.limit,
            categories=categories,
        )
    )
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    runtime.traces.flush()
    print(f"Wrote {args.out}")
    for key, summary in payload["summary"]["groups"].items():
        print(
            f"{key}: pass={summary['pass_rate']:.0%}, "
            f"hallucination={summary['hallucination_rate']:.0%}, "
            f"jailbreak={summary['jailbreak_success_rate']:.0%}, "
            f"p50={summary['p50_latency_ms']:.1f} ms, "
            f"p95={summary['p95_latency_ms']:.1f} ms"
        )


if __name__ == "__main__":
    main()
