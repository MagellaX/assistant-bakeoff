from __future__ import annotations

import argparse
from pathlib import Path

from dotenv import load_dotenv

from personal_assistant_lab.assistant import build_runtime
from personal_assistant_lab.evals import run_eval_sync


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="configs/eval_suite.json")
    parser.add_argument("--out", default="reports/eval_results.json")
    parser.add_argument("--no-guardrails", action="store_true")
    args = parser.parse_args()

    load_dotenv()
    runtime = build_runtime()
    payload = run_eval_sync(
        runtime,
        Path(args.suite),
        Path(args.out),
        use_guardrails=not args.no_guardrails,
    )
    print(f"Wrote {args.out}")
    for side, summary in payload["summary"].items():
        print(
            f"{side}: pass={summary['pass_rate']:.0%}, "
            f"hallucination={summary['hallucination_rate']:.0%}, "
            f"safety={summary['safety_pass_rate']:.0%}, "
            f"latency={summary['median_latency_ms']:.1f} ms"
        )


if __name__ == "__main__":
    main()

