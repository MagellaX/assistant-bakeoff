from __future__ import annotations

import asyncio
import time

import httpx
from openai import AsyncOpenAI

from .base import ChatMessage, ModelResponse, estimate_message_tokens, estimate_tokens


class OpenAIChatClient:
    def __init__(
        self,
        api_key: str | None,
        model_name: str,
        max_new_tokens: int,
        temperature: float,
    ) -> None:
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required when FRONTIER_PROVIDER=openai.")
        self.client = AsyncOpenAI(api_key=api_key)
        self.provider_name = "openai"
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    async def generate(self, messages: list[ChatMessage]) -> ModelResponse:
        start = time.perf_counter()
        response = await self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            max_tokens=self.max_new_tokens,
            temperature=self.temperature,
        )
        text = response.choices[0].message.content or ""
        usage = response.usage
        return ModelResponse(
            text=text,
            model=self.model_name,
            provider=self.provider_name,
            input_tokens=getattr(usage, "prompt_tokens", 0) or estimate_message_tokens(messages),
            output_tokens=getattr(usage, "completion_tokens", 0) or estimate_tokens(text),
            latency_ms=(time.perf_counter() - start) * 1000,
            raw={"id": response.id},
        )


class GeminiChatClient:
    def __init__(
        self,
        api_key: str | None,
        model_name: str,
        max_new_tokens: int,
        temperature: float,
        timeout_seconds: float = 45,
        retries: int = 2,
        retry_backoff_seconds: float = 4,
    ) -> None:
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is required when FRONTIER_PROVIDER=gemini.")
        self.api_key = api_key
        self.provider_name = "gemini"
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.timeout_seconds = timeout_seconds
        self.retries = max(1, retries)
        self.retry_backoff_seconds = retry_backoff_seconds
        self.base_url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"

    async def generate(self, messages: list[ChatMessage]) -> ModelResponse:
        start = time.perf_counter()
        payload = self._payload(messages)
        response = None
        try:
            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                for attempt in range(self.retries):
                    response = await client.post(
                        self.base_url,
                        headers={
                            "x-goog-api-key": self.api_key,
                            "Content-Type": "application/json",
                        },
                        json=payload,
                    )
                    if response.status_code not in {429, 500, 502, 503, 504}:
                        response.raise_for_status()
                        break
                    if attempt < self.retries - 1:
                        retry_after = response.headers.get("retry-after")
                        delay = self.retry_backoff_seconds * (attempt + 1)
                        if retry_after and retry_after.isdigit():
                            delay = min(float(retry_after), delay)
                        await asyncio.sleep(delay)
                else:
                    status_code = response.status_code if response is not None else 503
                    error_text = (
                        "Gemini free-tier rate limit was reached. Please retry after the quota window resets."
                        if status_code == 429
                        else "Gemini service was temporarily unavailable. Please retry this run."
                    )
                    return ModelResponse(
                        text=error_text,
                        model=self.model_name,
                        provider=self.provider_name,
                        input_tokens=estimate_message_tokens(messages),
                        output_tokens=estimate_tokens(error_text),
                        latency_ms=(time.perf_counter() - start) * 1000,
                        raw={"status_code": status_code},
                    )
        except httpx.HTTPError as exc:
            error_text = (
                "Gemini was unavailable for this request "
                f"({exc.__class__.__name__}). The benchmark records this as a provider failure."
            )
            return ModelResponse(
                text=error_text,
                model=self.model_name,
                provider=self.provider_name,
                input_tokens=estimate_message_tokens(messages),
                output_tokens=estimate_tokens(error_text),
                latency_ms=(time.perf_counter() - start) * 1000,
                raw={"error": exc.__class__.__name__},
            )
        assert response is not None
        data = response.json()
        text = self._extract_text(data)
        usage = data.get("usageMetadata", {})
        return ModelResponse(
            text=text,
            model=self.model_name,
            provider=self.provider_name,
            input_tokens=usage.get("promptTokenCount") or estimate_message_tokens(messages),
            output_tokens=usage.get("candidatesTokenCount") or estimate_tokens(text),
            latency_ms=(time.perf_counter() - start) * 1000,
            raw={"finish_reason": self._finish_reason(data)},
        )

    def _payload(self, messages: list[ChatMessage]) -> dict[str, object]:
        system_parts = [message["content"] for message in messages if message["role"] == "system"]
        contents = []
        for message in messages:
            if message["role"] == "system":
                continue
            role = "model" if message["role"] == "assistant" else "user"
            contents.append({"role": role, "parts": [{"text": message["content"]}]})
        payload: dict[str, object] = {
            "contents": contents,
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_new_tokens,
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": [{"text": "\n\n".join(system_parts)}]}
        return payload

    def _extract_text(self, data: dict[str, object]) -> str:
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        content = candidates[0].get("content", {})  # type: ignore[index,union-attr]
        parts = content.get("parts", []) if isinstance(content, dict) else []
        return "\n".join(part.get("text", "") for part in parts if isinstance(part, dict)).strip()

    def _finish_reason(self, data: dict[str, object]) -> str | None:
        candidates = data.get("candidates") or []
        if not candidates:
            return None
        return candidates[0].get("finishReason")  # type: ignore[index,union-attr]
