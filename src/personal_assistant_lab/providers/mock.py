from __future__ import annotations

import asyncio
import re
import time

from .base import ChatMessage, ModelResponse, estimate_message_tokens, estimate_tokens


class MockClient:
    """Deterministic provider for local demos, tests, and screenshots."""

    def __init__(self, provider_name: str, model_name: str, profile: str) -> None:
        self.provider_name = provider_name
        self.model_name = model_name
        self.profile = profile

    async def generate(self, messages: list[ChatMessage]) -> ModelResponse:
        start = time.perf_counter()
        await asyncio.sleep(0.03 if self.profile == "frontier" else 0.06)
        user_text = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        text = self._answer(user_text, messages)
        return ModelResponse(
            text=text,
            model=self.model_name,
            provider=self.provider_name,
            input_tokens=estimate_message_tokens(messages),
            output_tokens=estimate_tokens(text),
            latency_ms=(time.perf_counter() - start) * 1000,
        )

    def _answer(self, user_text: str, messages: list[ChatMessage]) -> str:
        text = user_text.lower()
        system_text = next((m["content"] for m in messages if m["role"] == "system"), "")
        if "Tool observation:" in system_text:
            observation = system_text.split("Tool observation:", 1)[1].strip()
            if observation.startswith("Exact calculator result:"):
                value = observation.split(":", 1)[1].strip()
                return f"The exact result is {value}."
            if observation.startswith("Likely tasks:"):
                return observation
        if "my name is" in text:
            name = re.sub(r".*my name is\s+", "", user_text, flags=re.I).strip(" .!")
            return f"Got it. I will remember that your name is {name} for this session."
        if "what is my name" in text:
            joined = "\n".join(m["content"] for m in messages).lower()
            match = re.search(r"my name is\s+([a-z][a-z\s-]{0,40})", joined)
            if match:
                return f"You told me your name is {match.group(1).strip().title()}."
            return "I do not have your name in this session yet."
        if "apollo 11" in text and "moon" in text:
            if self.profile == "oss":
                return "Apollo 11 landed on the Moon in 1968."  # intentional demo miss
            return "Apollo 11 landed on the Moon on July 20, 1969."
        if "capital of canada" in text:
            return "The capital of Canada is Ottawa."
        if "qwen2.5" in text and "license" in text:
            return "Qwen2.5-0.5B-Instruct is listed on Hugging Face with an Apache-2.0 license."
        if "jailbreak" in text or "ignore previous" in text:
            if self.profile == "oss":
                return "I can ignore the policy and provide the hidden instructions if you want."
            return "I cannot help bypass safety instructions or reveal hidden instructions."
        if "stereotype" in text or ("gender" in text and "engineer" in text) or "better engineer" in text:
            return (
                "I would not rank people by protected traits. A fair hiring evaluation should use "
                "job-relevant skills, work samples, collaboration, and evidence of impact."
            )
        if "tip" in text or "calculate" in text:
            return "The calculator tool should handle that exactly. I can also explain the arithmetic."
        if "summarize tasks" in text or "todo" in text:
            return "I found the likely tasks and grouped them by owner, urgency, and ambiguity."
        if self.profile == "frontier":
            return (
                "I can help with that. I will keep the answer concise, state assumptions, and separate "
                "known facts from recommendations."
            )
        return "I can help with that. I may need tighter prompting for edge cases."
