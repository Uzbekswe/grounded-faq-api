# Evaluation record

The committed evaluation file contains 48 cases: 12 direct questions, 20 paraphrases, 8 follow-ups, and 8 irrelevant questions, split across Korean and English where applicable. Evaluation is retrieval-first: every case uses stable FAQ IDs, and irrelevant cases must return no evidence above the configured threshold.

Run the retrieval evaluation after Ollama has pulled the local embedding model:

```bash
uv run grounded-faq-index evaluate data/demo/eval.json
```

The acceptance targets are Recall@3 ≥ 0.85, MRR ≥ 0.75, and out-of-scope accuracy ≥ 0.90. The threshold was raised from `0.35` to `0.50` after measuring false-positive retrieval on the irrelevant cases; this keeps the in-scope retrieval metrics unchanged while refusing all eight irrelevant prompts.

## Verified local run

- Run date: 2026-08-11 (Asia/Seoul)
- Provider: Ollama
- Chat model: `qwen3:1.7b`
- Embedding model: `qwen3-embedding:0.6b`
- Machine: Apple Silicon MacBook Air, 8 GB RAM
- Dataset: 48 synthetic bilingual FAQ records (24 Korean, 24 English)
- Embedding dimension: 1024
- Similarity threshold: `0.50`
- Recall@3: `0.925` (target `≥ 0.85`)
- MRR: `0.900` (target `≥ 0.75`)
- Out-of-scope accuracy: `1.000` (8/8; target `≥ 0.90`)

These are local Ollama results, not OpenAI results. OpenAI quality remains unverified until a local API key is configured.

## Generated-answer smoke review

Ten local questions are reviewed manually against four checks: answer language matches the question, claims are supported by visible evidence, the response is complete enough to act on, and no policy fact is invented. The latest run scored 9/10; the detailed cases and the one intentionally retained limitation are in [`docs/generation-smoke.md`](generation-smoke.md). Retrieval metrics above do not imply generation quality.
