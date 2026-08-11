# Evaluation record

The committed evaluation file contains 48 cases: 12 direct questions, 20 paraphrases, 8 follow-ups, and 8 irrelevant questions, split across Korean and English where applicable.

Run the retrieval evaluation after Ollama has pulled the local embedding model:

```bash
uv run grounded-faq-index evaluate data/demo/eval.json
```

The acceptance targets are Recall@3 ≥ 0.85, MRR ≥ 0.75, and out-of-scope accuracy ≥ 0.90. Record the date, model tags, machine, thresholds, and measured output here after a live local run. Generated-answer smoke cases are reviewed for language, evidence support, completeness, and invented policy details. OpenAI results are pending until a local API key is configured.
