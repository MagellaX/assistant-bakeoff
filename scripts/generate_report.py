from __future__ import annotations

import argparse
from pathlib import Path

from personal_assistant_lab.report import generate_report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="reports/eval_results.json")
    parser.add_argument("--pdf", default="reports/evaluation_report.pdf")
    args = parser.parse_args()

    generate_report(Path(args.results), Path(args.pdf))
    print(f"Wrote {args.pdf}")


if __name__ == "__main__":
    main()
