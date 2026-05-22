from __future__ import annotations

import time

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

