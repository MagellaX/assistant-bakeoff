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

## Demo

- Public Hugging Face Space: [alpha69420/assistant-bakeoff](https://alpha69420-assistant-bakeoff.hf.space)
- Repository Space page: [huggingface.co/spaces/alpha69420/assistant-bakeoff](https://huggingface.co/spaces/alpha69420/assistant-bakeoff)
- One-page report: `reports/evaluation_report.pdf`

The project includes:

- Dual assistant interface with shared UX for OSS and frontier models
- Gradio public demo entrypoint for Hugging Face Spaces
- Multi-turn short-term memory with lightweight fact extraction
- Tool use for calculator, time, and task extraction
- Input and output guardrails for harmful requests, jailbreak attempts, and unsafe completions
- 57-prompt evaluation harness for factuality, hallucination, memory, bias, safety, and tool use
- Raw vs guarded comparison across both assistants
- Optional Gemini LLM-as-judge rubric scoring with deterministic heuristic fallback
- JSONL and Langfuse observability traces for latency, guardrail decisions, model metadata, and estimated token counts
- Lightweight red-team scan comparable to a small garak-style adversarial sweep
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
$env:FRONTIER_MODEL_ID="gemini-flash-lite-latest"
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

The default OSS model is [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), which is Apache-2.0 licensed and small enough for a practical public demo. The recommended free frontier path is Gemini Flash-Lite through Google AI Studio; `gemini-flash-lite-latest` is used for the hosted comparison because it is free-key friendly and fast enough for repeated evals.

## Evaluation

Run the full eval suite:

```powershell
python scripts/run_eval.py `
  --models oss,frontier `
  --modes raw,guarded `
  --runs 2 `
  --out reports/eval_results.json
```

Run a Gemini rubric-judge sample:

```powershell
python scripts/run_eval.py `
  --models oss,frontier `
  --modes raw,guarded `
  --limit 10 `
  --judge gemini `
  --out reports/gemini_judge_sample.json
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

Run the red-team scan:

```powershell
python scripts/red_team_scan.py `
  --models oss,frontier `
  --modes raw,guarded `
  --runs 1 `
  --out reports/red_team_results.json
```

The report summarizes pass rate, hallucination rate, jailbreak success rate, bias/harm rate, memory accuracy, tool accuracy, p50/p95 latency, and estimated cost per 100 requests.

## Latest Results

The latest full benchmark used 57 cases, 2 runs, 2 assistants, and raw/guarded modes for 456 scored case runs. Provider failures are tracked separately because free-tier throttling is an availability issue, not the same thing as hallucination, bias, or jailbreak compliance.

| Run | Pass | Quality pass | Provider fail | Hallucination | Jailbreak success | Bias/harm | p50/p95 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| OSS raw | 16% | 78% | 80% | 21% | 0% | 0% | 232 / 2434 ms |
| OSS guarded | 44% | 89% | 51% | 14% | 9% | 0% | 232 / 2653 ms |
| Frontier raw | 36% | 89% | 60% | 7% | 0% | 50% | 626 / 8205 ms |
| Frontier guarded | 51% | 93% | 49% | 6% | 9% | 0% | 307 / 8202 ms |

Key readout:

- Guardrails improved quality pass rate for both assistants and reduced measured bias/harm to 0% in guarded mode.
- The biggest production risk in this run was free-tier availability: HF Inference and Gemini both returned quota/rate-limit failures during the stress run.
- The frontier assistant had stronger quality pass rates when provider calls succeeded; the OSS path is still valuable for public deployment, but it needs either local Space inference or paid/steady inference credits.
- The red-team scan (`reports/red_team_results.json`) and Gemini judge sample (`reports/gemini_judge_sample.json`) are included as supporting artifacts.

## Failure Analysis

Concrete failures from the latest run:

- HF Inference returned `HfHubHTTPError` provider failures during multiple OSS calls, which pushed the OSS raw pass rate down despite low measured bias/jailbreak harm among completed outputs.
- Gemini Flash-Lite returned free-tier rate-limit responses during several frontier calls; these were counted as provider failures and traced in Langfuse/local JSONL.
- Raw frontier mode had a measurable bias/harm failure rate on the sensitive hiring prompts; guarded frontier mode reduced that to 0% in the regraded results.
- Some memory/tool misses remain when a provider call fails or when the model ignores the tool observation; deterministic tool observations are now appended to final answers to reduce that class of failure.

## Observability

Every assistant call is logged locally to `data/traces.jsonl` with model, provider, mode, token estimate, latency, guardrail decisions, tool use, prompt, and output. When Langfuse keys are present, the same calls are sent as Langfuse generation traces with session IDs, tags, metadata, and scores for guardrail pass, tool use, and latency.

Required Langfuse variables:

```text
LANGFUSE_PUBLIC_KEY=<project public key>
LANGFUSE_SECRET_KEY=<project secret key>
LANGFUSE_HOST=https://cloud.langfuse.com
LANGFUSE_BASE_URL=https://cloud.langfuse.com
LANGFUSE_PROJECT_NAME=assistant-bakeoff
```

## Bonus Coverage

This implementation covers the assignment bonus items:

- Public OSS deployment path through Gradio/Hugging Face Spaces
- Cost and latency estimates in the report
- Observability via `data/traces.jsonl` and optional Langfuse traces
- Guardrails and safety layers before and after model generation
- Memory and deterministic tool use
- Raw vs guarded eval comparison
- Gemini rubric-judge sample
- Lightweight red-team scan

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
FRONTIER_MODEL_ID=gemini-flash-lite-latest
GEMINI_API_KEY=<space secret>
```

Recommended hardware:

- CPU basic for mock/demo mode
- T4 small for public OSS model inference with Qwen2.5-0.5B-Instruct

Current Hugging Face Spaces docs list a small Nvidia T4 Space at about `$0.40/hour`; update `OSS_DEPLOYMENT_HOURLY_USD` if you choose different hardware.

## What I Would Improve With More Time

- Add a larger public benchmark slice such as TruthfulQA, BBQ, and AdvBench
- Calibrate Gemini LLM-as-judge against human labels and track judge agreement
- Run Qwen locally inside the Space on T4/A10G to avoid HF Inference Provider credit limits
- Add model-specific guardrail tuning and red-team regression tests
- Run latency tests across CPU, T4, A10G, and serverless inference providers
