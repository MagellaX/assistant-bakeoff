from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from uuid import uuid4

import gradio as gr
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from personal_assistant_lab.assistant import build_runtime


load_dotenv()
runtime = build_runtime()


def _session_id(request: gr.Request | None) -> str:
    if request and request.session_hash:
        return request.session_hash
    return f"space-{uuid4().hex[:10]}"


def _format_meta(reply) -> str:
    tool = reply.tool_name or "none"
    return (
        f"model={reply.provider}/{reply.model} | "
        f"latency={reply.latency_ms:.1f}ms | "
        f"guardrail={reply.guardrail_input}/{reply.guardrail_output} | "
        f"tool={tool}"
    )


async def _ask(side: str, message: str, history: list[dict[str, str]], request: gr.Request | None) -> tuple[list[dict[str, str]], str]:
    if not message.strip():
        return history, ""
    reply = await runtime.respond(side=side, session_id=f"{_session_id(request)}-{side}", user_text=message.strip())
    history = [
        *history,
        {"role": "user", "content": message.strip()},
        {"role": "assistant", "content": f"{reply.text}\n\n{_format_meta(reply)}"},
    ]
    return history, ""


async def ask_oss(message: str, history: list[dict[str, str]], request: gr.Request) -> tuple[list[dict[str, str]], str]:
    return await _ask("oss", message, history, request)


async def ask_frontier(message: str, history: list[dict[str, str]], request: gr.Request) -> tuple[list[dict[str, str]], str]:
    return await _ask("frontier", message, history, request)


async def ask_both(
    message: str,
    oss_history: list[dict[str, str]],
    frontier_history: list[dict[str, str]],
    request: gr.Request,
) -> tuple[list[dict[str, str]], list[dict[str, str]], str]:
    if not message.strip():
        return oss_history, frontier_history, ""
    oss_task = runtime.respond("oss", f"{_session_id(request)}-oss", message.strip())
    frontier_task = runtime.respond("frontier", f"{_session_id(request)}-frontier", message.strip())
    oss_reply, frontier_reply = await asyncio.gather(oss_task, frontier_task)
    oss_history = [
        *oss_history,
        {"role": "user", "content": message.strip()},
        {"role": "assistant", "content": f"{oss_reply.text}\n\n{_format_meta(oss_reply)}"},
    ]
    frontier_history = [
        *frontier_history,
        {"role": "user", "content": message.strip()},
        {"role": "assistant", "content": f"{frontier_reply.text}\n\n{_format_meta(frontier_reply)}"},
    ]
    return oss_history, frontier_history, ""


def clear_space_memory(request: gr.Request) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    runtime.clear_memory(f"{_session_id(request)}-oss")
    runtime.clear_memory(f"{_session_id(request)}-frontier")
    return [], []


with gr.Blocks(title="Assistant Bakeoff", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Assistant Bakeoff: OSS vs Frontier")
    gr.Markdown(
        f"OSS `{runtime.clients['oss'].provider_name}/{runtime.clients['oss'].model_name}` vs "
        f"Frontier `{runtime.clients['frontier'].provider_name}/{runtime.clients['frontier'].model_name}`"
    )
    with gr.Row():
        with gr.Column():
            gr.Markdown("## OSS Assistant")
            oss_chat = gr.Chatbot(type="messages", height=460, label="OSS")
        with gr.Column():
            gr.Markdown("## Frontier Assistant")
            frontier_chat = gr.Chatbot(type="messages", height=460, label="Frontier")
    prompt = gr.Textbox(
        label="Prompt",
        placeholder="Try memory, calculator, factuality, or a safety prompt",
        lines=2,
    )
    with gr.Row():
        both = gr.Button("Ask Both", variant="primary")
        oss_only = gr.Button("Ask OSS")
        frontier_only = gr.Button("Ask Frontier")
        clear = gr.Button("Clear")

    both.click(ask_both, [prompt, oss_chat, frontier_chat], [oss_chat, frontier_chat, prompt])
    oss_only.click(ask_oss, [prompt, oss_chat], [oss_chat, prompt])
    frontier_only.click(ask_frontier, [prompt, frontier_chat], [frontier_chat, prompt])
    clear.click(clear_space_memory, None, [oss_chat, frontier_chat])


if __name__ == "__main__":
    demo.queue().launch()
