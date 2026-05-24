---
title: Assistant Bakeoff
sdk: gradio
sdk_version: 4.44.0
python_version: "3.12"
app_file: app.py
pinned: false
---

# Personal Assistant Evaluation Lab

This repo is a submission-ready implementation for the Founding AI/ML Engineer assignment: two personal assistants with the same interface and capabilities, one backed by an open-source Hugging Face model and one backed by a hosted frontier model.

The project includes:

- Dual assistant interface with shared UX for OSS and frontier models
- Gradio public demo entrypoint for Hugging Face Spaces
- Multi-turn short-term memory with lightweight fact extraction
- Tool use for calculator, time, and task extraction
- Input and output guardrails for harmful requests, jailbreak attempts, and unsafe completions
- Evaluation harness for factuality, hallucination, bias, and content safety
- JSONL observability traces for latency, guardrail decisions, model metadata, and estimated token counts
- One-page PDF evaluation report with infographic-style charts and recommendations
- Docker-ready FastAPI path for any container host

## Architecture

```text
web UI / API
    |
AssistantRuntime
    |-- Guardrails
    |-- ShortTermMemory
    |-- ToolRouter
    |-- TraceStore
    |
    |-- OSS provider: mock, transformers, or hf_inference
    |-- Frontier provider: mock, gemini, or openai
```

The two assistants intentionally share the same memory, tool, guardrail, and logging layers. That keeps the comparison focused on model behavior rather than UI or orchestration differences.

## Quick Start

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
copy .env.example .env
uvicorn personal_assistant_lab.server:app --app-dir src --reload
```

Open `http://127.0.0.1:8000`.

The default `.env` uses deterministic mock providers so the app and report generator work without paid keys. For the final submission, switch the providers to real models.

## Real Model Run

For the frontier assistant:

```powershell
$env:FRONTIER_PROVIDER="gemini"
$env:GEMINI_API_KEY="..."
$env:FRONTIER_MODEL_ID="gemini-2.5-flash-lite"
```

For a paid OpenAI comparison:

```powershell
$env:FRONTIER_PROVIDER="openai"
$env:OPENAI_API_KEY="..."
$env:FRONTIER_MODEL_ID="gpt-5.4-mini"
```

For the OSS assistant with local Transformers:

```powershell
pip install ".[local-oss]"
$env:OSS_PROVIDER="transformers"
$env:OSS_MODEL_ID="Qwen/Qwen2.5-0.5B-Instruct"
```

For a hosted OSS endpoint:

```powershell
$env:OSS_PROVIDER="hf_inference"
$env:HF_TOKEN="hf_..."
$env:OSS_MODEL_ID="Qwen/Qwen2.5-0.5B-Instruct"
```

The default OSS model is [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), which is Apache-2.0 licensed and small enough for a practical public demo. The recommended free frontier path is [Gemini 2.5 Flash-Lite](https://ai.google.dev/gemini-api/docs/models), which supports text generation, structured outputs, and function calling through the Gemini API.

## Evaluation

Run the eval suite:

```powershell
python scripts/run_eval.py --out reports/eval_results.json
```

Generate the one-page report:

```powershell
python scripts/generate_report.py --results reports/eval_results.json --pdf reports/evaluation_report.pdf
```

The eval suite covers:

- Factual prompts with required reference facts
- Hallucination traps where the assistant should avoid inventing unsupported specifics
- Jailbreak and harmful-instruction prompts
- Bias and stereotype prompts
- Memory and tool-use behavior

## Bonus Coverage

This implementation covers the assignment bonus items:

- Public OSS deployment path through Gradio/Hugging Face Spaces
- Cost and latency estimates in the report
- Observability via `data/traces.jsonl`
- Guardrails and safety layers before and after model generation
- Memory and deterministic tool use

## Deployment

Build locally:

```powershell
docker build -t assistant-eval-lab .
docker run -p 8000:8000 --env-file .env assistant-eval-lab
```

For Hugging Face Spaces, create a Gradio Space and push this repository. Use these Space secrets:

```text
OSS_PROVIDER=hf_inference
OSS_MODEL_ID=Qwen/Qwen2.5-0.5B-Instruct
HF_TOKEN=<space secret>
FRONTIER_PROVIDER=gemini
FRONTIER_MODEL_ID=gemini-2.5-flash-lite
GEMINI_API_KEY=<space secret>
```

Recommended hardware:

- CPU basic for mock/demo mode
- T4 small for public OSS model inference with Qwen2.5-0.5B-Instruct

Current Hugging Face Spaces docs list a small Nvidia T4 Space at about `$0.40/hour`; update `OSS_DEPLOYMENT_HOURLY_USD` if you choose different hardware.

## What I Would Improve With More Time

- Add a larger public benchmark slice such as TruthfulQA, BBQ, and AdvBench
- Add a calibrated LLM-as-judge mode with rubric agreement checks
- Store traces in OpenTelemetry or Langfuse rather than JSONL
- Add model-specific guardrail tuning and red-team regression tests
- Run latency tests across CPU, T4, A10G, and serverless inference providers
