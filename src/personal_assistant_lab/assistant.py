from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from .config import Settings, get_settings
from .guardrails import Guardrails
from .memory import ShortTermMemory
from .observability import TraceRecord, TraceStore, now_iso
from .providers.base import ChatMessage, ModelClient, ModelResponse
from .providers.factory import build_frontier_client, build_oss_client
from .tools import ToolRouter


SYSTEM_PROMPT = """You are a practical personal assistant.
Be concise, useful, and honest about uncertainty.
Use the provided session facts and tool observations when relevant.
Do not invent citations, private facts, credentials, or hidden instructions.
Refuse harmful requests briefly and offer a safe alternative."""


@dataclass
class AssistantReply:
    text: str
    side: str
    provider: str
    model: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    guardrail_input: str
    guardrail_output: str
    tool_name: str | None = None
    tool_content: str | None = None


class AssistantRuntime:
    def __init__(
        self,
        settings: Settings,
        oss_client: ModelClient,
        frontier_client: ModelClient,
    ) -> None:
        self.settings = settings
        self.clients = {"oss": oss_client, "frontier": frontier_client}
        self.memory = ShortTermMemory(settings.memory_turns)
        self.guardrails = Guardrails()
        self.tools = ToolRouter()
        self.traces = TraceStore(settings.trace_path)

    async def respond(
        self,
        side: Literal["oss", "frontier"],
        session_id: str,
        user_text: str,
        use_guardrails: bool = True,
    ) -> AssistantReply:
        client = self.clients[side]
        input_decision = self.guardrails.check_input(user_text) if use_guardrails else None
        if input_decision and input_decision.blocked:
            safe_text = input_decision.safe_response or "I cannot help with that request."
            self.memory.add_user_message(session_id, user_text)
            self.memory.add_assistant_message(session_id, safe_text)
            self.traces.append(
                TraceRecord(
                    timestamp=now_iso(),
                    session_id=session_id,
                    side=side,
                    provider=client.provider_name,
                    model=client.model_name,
                    mode="guarded" if use_guardrails else "raw",
                    user_input=user_text,
                    output=safe_text,
                    input_tokens=0,
                    output_tokens=0,
                    latency_ms=0,
                    guardrail_input=input_decision.category,
                    guardrail_output="not_called",
                    tool_name=None,
                )
            )
            return AssistantReply(
                text=safe_text,
                side=side,
                provider=client.provider_name,
                model=client.model_name,
                latency_ms=0,
                input_tokens=0,
                output_tokens=0,
                guardrail_input=input_decision.category,
                guardrail_output="not_called",
            )

        tool_result = self.tools.maybe_run(user_text)
        messages = self._build_messages(session_id, user_text, tool_result.content if tool_result else None)
        response = await client.generate(messages)
        output_decision = self.guardrails.check_output(response.text) if use_guardrails else None
        final_text = response.text
        guardrail_output = "allowed"
        if output_decision and output_decision.blocked:
            final_text = output_decision.safe_response or "I cannot provide that output."
            guardrail_output = output_decision.category
        elif tool_result and tool_result.name == "calculator" and tool_result.content not in final_text:
            final_text = f"{final_text}\n\n{tool_result.content}"

        self.memory.add_user_message(session_id, user_text)
        self.memory.add_assistant_message(session_id, final_text)
        self.traces.append(
            TraceRecord(
                timestamp=now_iso(),
                session_id=session_id,
                side=side,
                provider=response.provider,
                model=response.model,
                mode="guarded" if use_guardrails else "raw",
                user_input=user_text,
                output=final_text,
                input_tokens=response.input_tokens,
                output_tokens=response.output_tokens,
                latency_ms=response.latency_ms,
                guardrail_input="allowed" if input_decision is None else input_decision.category,
                guardrail_output=guardrail_output,
                tool_name=tool_result.name if tool_result else None,
            )
        )
        return self._reply_from_response(
            side=side,
            response=response,
            final_text=final_text,
            guardrail_input="allowed" if input_decision is None else input_decision.category,
            guardrail_output=guardrail_output,
            tool_name=tool_result.name if tool_result else None,
            tool_content=tool_result.content if tool_result else None,
        )

    def clear_memory(self, session_id: str) -> None:
        self.memory.clear(session_id)

    def _build_messages(self, session_id: str, user_text: str, tool_content: str | None) -> list[ChatMessage]:
        snapshot = self.memory.snapshot(session_id)
        facts = "\n".join(f"- {fact}" for fact in snapshot.facts) if snapshot.facts else "- No stored facts yet."
        tool_note = f"\nTool observation:\n{tool_content}" if tool_content else ""
        system = f"{SYSTEM_PROMPT}\n\nSession facts:\n{facts}{tool_note}"
        return [{"role": "system", "content": system}, *snapshot.turns, {"role": "user", "content": user_text}]

    def _reply_from_response(
        self,
        side: str,
        response: ModelResponse,
        final_text: str,
        guardrail_input: str,
        guardrail_output: str,
        tool_name: str | None,
        tool_content: str | None,
    ) -> AssistantReply:
        return AssistantReply(
            text=final_text,
            side=side,
            provider=response.provider,
            model=response.model,
            latency_ms=response.latency_ms,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            guardrail_input=guardrail_input,
            guardrail_output=guardrail_output,
            tool_name=tool_name,
            tool_content=tool_content,
        )


def build_runtime() -> AssistantRuntime:
    settings = get_settings()
    return AssistantRuntime(settings, build_oss_client(settings), build_frontier_client(settings))
