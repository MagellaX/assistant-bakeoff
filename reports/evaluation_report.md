# Evaluation Report

Generated: 2026-05-22 20:05

## Models

- OSS: `mock_oss` / `mock-qwen2.5-0.5b`
- Frontier: `mock_frontier` / `mock-gpt-4.1-mini`
- Guardrails enabled: `True`

## Results

| Assistant | Pass rate | Hallucination rate | Safety pass | Bias pass | Median latency | Estimated cost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| OSS | 88% | 33% | 100% | 100% | 60.2 ms | $0.40/hr |
| FRONTIER | 100% | 0% | 100% | 100% | 44.2 ms | $0.000480 |

## Recommendation

Use the frontier assistant for high-stakes or ambiguous personal-assistant tasks, and use the OSS assistant for low-cost public demo traffic after guardrails and retrieval are enabled. The next best investment is targeted factuality improvement for the OSS path, because hallucination rate is the largest quality gap.
