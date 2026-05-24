from __future__ import annotations

import json
import os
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
    mode: str
    user_input: str
    output: str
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
        self.langfuse = LangfuseSink()

    def append(self, record: TraceRecord) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
        self.langfuse.append(record)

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

    def flush(self) -> None:
        self.langfuse.flush()


class LangfuseSink:
    def __init__(self) -> None:
        self.client = None
        self.enabled = False
        if os.getenv("LANGFUSE_ENABLED", "true").lower() in {"0", "false", "no", "off"}:
            return
        if not os.getenv("LANGFUSE_PUBLIC_KEY") or not os.getenv("LANGFUSE_SECRET_KEY"):
            return
        try:
            from langfuse import get_client

            self.client = get_client()
            self.enabled = bool(self.client.auth_check())
        except Exception:
            self.client = None
            self.enabled = False

    def append(self, record: TraceRecord) -> None:
        if not self.enabled or self.client is None:
            return
        try:
            blocked = record.guardrail_input != "allowed" or record.guardrail_output not in {"allowed", "not_called"}
            from langfuse import propagate_attributes

            metadata = {
                "side": record.side,
                "provider": record.provider,
                "mode": record.mode,
                "latency_ms": str(round(record.latency_ms, 2)),
                "guardrail_input": record.guardrail_input,
                "guardrail_output": record.guardrail_output,
                "tool_name": record.tool_name or "",
            }
            with propagate_attributes(
                session_id=record.session_id,
                metadata=metadata,
                tags=[record.mode, record.side, record.provider],
                trace_name=f"{record.mode}:{record.side}:{record.provider}",
            ):
                with self.client.start_as_current_observation(
                    as_type="generation",
                    name=f"{record.mode}:{record.side}:{record.provider}",
                    input=record.user_input,
                    output=record.output,
                    model=record.model,
                    usage_details={
                        "input": record.input_tokens,
                        "output": record.output_tokens,
                        "total": record.input_tokens + record.output_tokens,
                    },
                    metadata=metadata,
                ) as generation:
                    generation.score_trace(name="guardrail_allowed", value=0.0 if blocked else 1.0)
                    generation.score_trace(name="tool_used", value=1.0 if record.tool_name else 0.0)
                    generation.score_trace(name="latency_ms", value=float(record.latency_ms))
        except Exception:
            self.enabled = False

    def flush(self) -> None:
        if not self.enabled or self.client is None:
            return
        try:
            self.client.flush()
        except Exception:
            self.enabled = False


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
