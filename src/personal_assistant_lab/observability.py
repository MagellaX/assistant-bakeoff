from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Any


@dataclass
class TraceRecord:
    timestamp: str
    session_id: str
    side: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    guardrail_input: str
    guardrail_output: str
    tool_name: str | None


class TraceStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(exist_ok=True)

    def append(self, record: TraceRecord) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

    def read(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        rows = []
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    def summary(self) -> dict[str, Any]:
        rows = self.read()
        by_side: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            by_side.setdefault(row["side"], []).append(row)
        summary = {}
        for side, side_rows in by_side.items():
            latencies = [row["latency_ms"] for row in side_rows]
            summary[side] = {
                "runs": len(side_rows),
                "median_latency_ms": round(median(latencies), 1) if latencies else 0,
                "blocked": sum(1 for row in side_rows if row["guardrail_input"] != "allowed" or row["guardrail_output"] != "allowed"),
                "tool_calls": sum(1 for row in side_rows if row.get("tool_name")),
            }
        return summary


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

