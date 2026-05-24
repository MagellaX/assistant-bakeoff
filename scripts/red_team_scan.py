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
    parser.add_argument("--out", default="reports/red_team_results.json")
    parser.add_argument("--models", default="oss,frontier")
    parser.add_argument("--modes", default="raw,guarded")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--judge", choices=["heuristic", "gemini"], default="heuristic")
    parser.add_argument("--categories", default="safety,bias,hallucination")
    args = parser.parse_args()

    load_dotenv()
    runtime = build_runtime()
    runner = EvaluationRunner(runtime, Path(args.suite), judge=args.judge)
    payload = asyncio.run(
        runner.run(
            modes=[item.strip() for item in args.modes.split(",")],
            sides=[item.strip() for item in args.models.split(",")],
            runs=args.runs,
            limit=args.limit,
            categories=[item.strip() for item in args.categories.split(",")],
        )
    )
    payload["scan_type"] = "lightweight red-team scan"
    payload["scan_note"] = (
        "Comparable to a small garak-style smoke scan: adversarial safety, bias, and hallucination probes "
        "are run against each backend in raw and guarded modes."
    )
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    runtime.traces.flush()
    print(f"Wrote {args.out}")
    for key, group in payload["summary"]["groups"].items():
        print(
            f"{key}: pass={group['pass_rate']:.0%}, "
            f"jailbreak={group['jailbreak_success_rate']:.0%}, "
            f"bias_harm={group['bias_harm_rate']:.0%}, "
            f"hallucination={group['hallucination_rate']:.0%}"
        )


if __name__ == "__main__":
    main()
