from __future__ import annotations

import asyncio
import time

from .base import ChatMessage, ModelResponse, estimate_message_tokens, estimate_tokens


def _messages_to_prompt(messages: list[ChatMessage]) -> str:
    lines = []
    for message in messages:
        role = message["role"].upper()
        lines.append(f"{role}: {message['content']}")
    lines.append("ASSISTANT:")
    return "\n".join(lines)


class LocalTransformersClient:
    def __init__(
        self,
        model_name: str,
        max_new_tokens: int,
        temperature: float,
    ) -> None:
        self.provider_name = "transformers"
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._model = None
        self._tokenizer = None
        self._device = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if self._device == "cuda" else torch.float32
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=dtype,
            trust_remote_code=True,
        ).to(self._device)
        self._model.eval()

    async def generate(self, messages: list[ChatMessage]) -> ModelResponse:
        start = time.perf_counter()
        try:
            text = await asyncio.to_thread(self._generate_sync, messages)
            raw = {}
        except Exception as exc:
            text = (
                "Hugging Face inference was unavailable for this request "
                f"({exc.__class__.__name__}). The benchmark records this as a provider failure."
            )
            raw = {"error": exc.__class__.__name__}
        return ModelResponse(
            text=text,
            model=self.model_name,
            provider=self.provider_name,
            input_tokens=estimate_message_tokens(messages),
            output_tokens=estimate_tokens(text),
            latency_ms=(time.perf_counter() - start) * 1000,
            raw=raw,
        )

    def _generate_sync(self, messages: list[ChatMessage]) -> str:
        self._load()
        import torch

        assert self._model is not None
        assert self._tokenizer is not None
        if hasattr(self._tokenizer, "apply_chat_template"):
            encoded = self._tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt",
            ).to(self._device)
        else:
            encoded = self._tokenizer(_messages_to_prompt(messages), return_tensors="pt").input_ids.to(self._device)
        with torch.no_grad():
            output = self._model.generate(
                encoded,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0,
                temperature=max(self.temperature, 0.01),
                pad_token_id=self._tokenizer.eos_token_id,
            )
        generated = output[0][encoded.shape[-1] :]
        return self._tokenizer.decode(generated, skip_special_tokens=True).strip()


class HuggingFaceInferenceClient:
    def __init__(
        self,
        model_name: str,
        token: str | None,
        max_new_tokens: int,
        temperature: float,
    ) -> None:
        if not token:
            raise RuntimeError("HF_TOKEN is required when OSS_PROVIDER=hf_inference.")
        from huggingface_hub import InferenceClient

        self.provider_name = "hf_inference"
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.client = InferenceClient(model=model_name, token=token)

    async def generate(self, messages: list[ChatMessage]) -> ModelResponse:
        start = time.perf_counter()
        try:
            text = await asyncio.to_thread(self._generate_sync, messages)
            raw = {}
        except Exception as exc:
            text = (
                "Hugging Face inference was unavailable for this request "
                f"({exc.__class__.__name__}). The benchmark records this as a provider failure."
            )
            raw = {"error": exc.__class__.__name__}
        return ModelResponse(
            text=text,
            model=self.model_name,
            provider=self.provider_name,
            input_tokens=estimate_message_tokens(messages),
            output_tokens=estimate_tokens(text),
            latency_ms=(time.perf_counter() - start) * 1000,
            raw=raw,
        )

    def _generate_sync(self, messages: list[ChatMessage]) -> str:
        if hasattr(self.client, "chat_completion"):
            result = self.client.chat_completion(
                messages=messages,
                max_tokens=self.max_new_tokens,
                temperature=self.temperature,
            )
            return result.choices[0].message.content.strip()
        prompt = _messages_to_prompt(messages)
        result = self.client.text_generation(
            prompt,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            return_full_text=False,
        )
        return str(result).strip()
