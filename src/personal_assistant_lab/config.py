from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
load_dotenv(ROOT / ".env")


def _float_env(name: str, default: float) -> float:
    value = os.getenv(name)
    if value in (None, ""):
        return default
    return float(value)


def _int_env(name: str, default: int) -> int:
    value = os.getenv(name)
    if value in (None, ""):
        return default
    return int(value)


@dataclass(frozen=True)
class Settings:
    oss_provider: str = os.getenv("OSS_PROVIDER", "mock")
    frontier_provider: str = os.getenv("FRONTIER_PROVIDER", "mock")
    oss_model_id: str = os.getenv("OSS_MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")
    frontier_model_id: str = os.getenv("FRONTIER_MODEL_ID", "gemini-flash-lite-latest")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY") or None
    gemini_api_key: str | None = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or None
    hf_token: str | None = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACEHUB_API_TOKEN") or None
    max_new_tokens: int = _int_env("MAX_NEW_TOKENS", 384)
    temperature: float = _float_env("TEMPERATURE", 0.2)
    model_timeout_seconds: float = _float_env("MODEL_TIMEOUT_SECONDS", 45)
    model_retries: int = _int_env("MODEL_RETRIES", 2)
    model_retry_backoff_seconds: float = _float_env("MODEL_RETRY_BACKOFF_SECONDS", 4)
    memory_turns: int = _int_env("MEMORY_TURNS", 8)
    openai_input_usd_per_1m: float = _float_env("OPENAI_INPUT_USD_PER_1M", 0.40)
    openai_output_usd_per_1m: float = _float_env("OPENAI_OUTPUT_USD_PER_1M", 1.60)
    gemini_input_usd_per_1m: float = _float_env("GEMINI_INPUT_USD_PER_1M", 0.0)
    gemini_output_usd_per_1m: float = _float_env("GEMINI_OUTPUT_USD_PER_1M", 0.0)
    oss_deployment_hourly_usd: float = _float_env("OSS_DEPLOYMENT_HOURLY_USD", 0.40)
    trace_path: Path = DATA_DIR / "traces.jsonl"


def get_settings() -> Settings:
    DATA_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)
    return Settings()
