from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .assistant import build_runtime
from .config import ROOT
from .evals import EvaluationRunner


WEB_DIR = Path(__file__).resolve().parent / "web"
CONFIGS_DIR = ROOT / "configs"
REPORTS_DIR = ROOT / "reports"

app = FastAPI(title="Personal Assistant Evaluation Lab")
runtime = build_runtime()

app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")


class ChatRequest(BaseModel):
    side: str = Field(pattern="^(oss|frontier)$")
    message: str = Field(min_length=1, max_length=4000)
    session_id: str = "default"


class EvalRequest(BaseModel):
    guardrails: bool = True


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/config")
def config() -> dict[str, object]:
    return {
        "oss": {
            "provider": runtime.clients["oss"].provider_name,
            "model": runtime.clients["oss"].model_name,
        },
        "frontier": {
            "provider": runtime.clients["frontier"].provider_name,
            "model": runtime.clients["frontier"].model_name,
        },
    }


@app.post("/api/chat")
async def chat(request: ChatRequest) -> dict[str, object]:
    reply = await runtime.respond(
        side=request.side,  # type: ignore[arg-type]
        session_id=request.session_id,
        user_text=request.message,
    )
    return reply.__dict__


@app.post("/api/evaluate")
async def evaluate(request: EvalRequest) -> dict[str, object]:
    runner = EvaluationRunner(runtime, CONFIGS_DIR / "eval_suite.json")
    payload = await runner.run(use_guardrails=request.guardrails)
    REPORTS_DIR.mkdir(exist_ok=True)
    out = REPORTS_DIR / f"eval_results_{uuid4().hex[:8]}.json"
    out.write_text(__import__("json").dumps(payload, indent=2), encoding="utf-8")
    return {"path": str(out), **payload}


@app.post("/api/memory/{session_id}/clear")
def clear_memory(session_id: str) -> dict[str, str]:
    runtime.clear_memory(session_id)
    return {"status": "cleared"}


@app.get("/api/metrics")
def metrics() -> dict[str, object]:
    return runtime.traces.summary()

