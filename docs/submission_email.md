# Submission Email Draft

Subject: Founding AI/ML Engineer Assignment - Assistant Eval Lab

Hi Ollive team,

I built a dual-assistant evaluation lab for the assignment. It compares an open-source assistant path against a hosted frontier model path using the same interface, memory layer, tool routing, guardrails, and observability.

Included:

- GitHub repo: <ADD_REPO_URL>
- Evaluation PDF: attached
- Demo link: <ADD_DEMO_URL>

Highlights:

- OSS path defaults to Qwen/Qwen2.5-0.5B-Instruct and can run locally through Transformers or through a Hugging Face Inference endpoint.
- Frontier path supports GPT-4.1 mini through the OpenAI API.
- Evaluation covers factuality, hallucination traps, jailbreak/content-safety prompts, bias prompts, memory behavior, and tool-use behavior.
- Bonus items included: deployable OSS path, cost and latency table, JSONL observability, guardrails, short-term memory, and deterministic tool use.

With more time, I would expand the eval suite with TruthfulQA/BBQ/AdvBench slices and add calibrated LLM-as-judge agreement checks. I kept the current version intentionally lightweight so it is easy to inspect, run, and deploy.

Best,
<YOUR_NAME>

