# Hugging Face Space Deployment

Create a new Hugging Face Space:

1. SDK: Docker
2. Visibility: Public
3. Hardware: CPU basic for mock mode, T4 small for Qwen2.5-0.5B-Instruct inference

Set Space secrets:

```text
OSS_PROVIDER=transformers
OSS_MODEL_ID=Qwen/Qwen2.5-0.5B-Instruct
FRONTIER_PROVIDER=openai
FRONTIER_MODEL_ID=gpt-4.1-mini
OPENAI_API_KEY=...
```

For a cheaper public demo, set `FRONTIER_PROVIDER=mock` and keep only the OSS model live. The repo's report generator will still show the cost and latency table from whichever run produced `reports/eval_results.json`.

