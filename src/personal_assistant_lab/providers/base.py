from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


ChatMessage = dict[str, str]


@dataclass
class ModelResponse:
    text: str
    model: str
    provider: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)


class ModelClient(Protocol):
    provider_name: str
    model_name: str

    async def generate(self, messages: list[ChatMessage]) -> ModelResponse:
        """Generate a chat completion."""


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def estimate_message_tokens(messages: list[ChatMessage]) -> int:
    return sum(estimate_tokens(message.get("content", "")) + 4 for message in messages)

