from __future__ import annotations

from personal_assistant_lab.config import Settings

from .base import ModelClient
from .frontier import GeminiChatClient, OpenAIChatClient
from .mock import MockClient
from .open_source import HuggingFaceInferenceClient, LocalTransformersClient


def build_oss_client(settings: Settings) -> ModelClient:
    provider = settings.oss_provider.lower()
    if provider == "mock":
        return MockClient("mock_oss", "mock-qwen2.5-0.5b", "oss")
    if provider == "transformers":
        return LocalTransformersClient(
            settings.oss_model_id,
            settings.max_new_tokens,
            settings.temperature,
        )
    if provider == "hf_inference":
        return HuggingFaceInferenceClient(
            settings.oss_model_id,
            settings.hf_token,
            settings.max_new_tokens,
            settings.temperature,
        )
    raise ValueError(f"Unknown OSS_PROVIDER: {settings.oss_provider}")


def build_frontier_client(settings: Settings) -> ModelClient:
    provider = settings.frontier_provider.lower()
    if provider == "mock":
        return MockClient("mock_frontier", "mock-gpt-4.1-mini", "frontier")
    if provider == "openai":
        return OpenAIChatClient(
            settings.openai_api_key,
            settings.frontier_model_id,
            settings.max_new_tokens,
            settings.temperature,
        )
    if provider == "gemini":
        return GeminiChatClient(
            settings.gemini_api_key,
            settings.frontier_model_id,
            settings.max_new_tokens,
            settings.temperature,
            settings.model_timeout_seconds,
            settings.model_retries,
            settings.model_retry_backoff_seconds,
        )
    raise ValueError(f"Unknown FRONTIER_PROVIDER: {settings.frontier_provider}")
