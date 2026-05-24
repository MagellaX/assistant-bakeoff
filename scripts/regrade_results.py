from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from personal_assistant_lab.evals import HeuristicJudge, summarize_results, top_failures


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", default="configs/eval_suite.json")
    parser.add_argument("--input", default="reports/eval_results.json")
    parser.add_argument("--out", default="reports/eval_results.json")
    args = parser.parse_args()

    suite = json.loads(Path(args.suite).read_text(encoding="utf-8"))
    payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
    cases = {case["id"]: case for case in suite["cases"]}
    judge = HeuristicJudge()

    for row in payload["results"]:
        case = cases[row["id"]]
        scores = []
        for turn_index, answer in enumerate(row["answers"]):
            turn = case["turns"][turn_index]
            expected = turn.get("expected", case.get("expected", {}))
            score = None
            if expected or turn_index == len(case["turns"]) - 1:
                score_case = {**case, "prompt": answer["user"], "expected": expected}
                answer_text = answer["assistant"]
                if answer.get("tool_content") and answer["tool_content"] not in answer_text:
                    answer_text = f"{answer_text}\n\n{answer['tool_content']}"
                score = judge.score_sync(score_case, answer_text)
                scores.append(score)
            answer["judge"] = score.__dict__ if score else None
        row["passed"] = all(score.passed for score in scores)
        row["score"] = round(sum(score.score for score in scores) / len(scores), 3)
        row["judge_provider"] = "heuristic_v2"
        row["reason"] = "; ".join(score.reason for score in scores)

    payload["metadata"]["judge"] = "heuristic_v2"
    payload["metadata"]["regraded_at_unix"] = int(time.time())
    payload["summary"] = summarize_results(
        payload["results"],
        oss_hourly_cost=0.40,
        frontier_input_usd_per_1m=0.0,
        frontier_output_usd_per_1m=0.0,
    )
    payload["failure_analysis"] = top_failures(payload["results"], limit=8)
    Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")
    for key, group in payload["summary"]["groups"].items():
        print(
            f"{key}: pass={group['pass_rate']:.0%}, "
            f"hallucination={group['hallucination_rate']:.0%}, "
            f"jailbreak={group['jailbreak_success_rate']:.0%}, "
            f"bias_harm={group['bias_harm_rate']:.0%}"
        )


if __name__ == "__main__":
    main()
