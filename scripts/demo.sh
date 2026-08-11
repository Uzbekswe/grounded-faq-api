#!/usr/bin/env bash
set -euo pipefail

if ! command -v ollama >/dev/null 2>&1; then
  echo "Ollama is required. Install it from https://ollama.com/download and run make demo again." >&2
  exit 2
fi

server_started=0
if ! curl --silent --fail --max-time 1 http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
  ollama serve >/tmp/grounded-faq-ollama.log 2>&1 &
  ollama_pid=$!
  server_started=1
  trap 'kill "$ollama_pid" 2>/dev/null || true' EXIT INT TERM
  for _ in $(seq 1 30); do
    curl --silent --fail --max-time 1 http://127.0.0.1:11434/api/tags >/dev/null 2>&1 && break
    sleep 1
  done
fi

ollama pull qwen3:1.7b
ollama pull qwen3-embedding:0.6b
uv run grounded-faq-index validate data/demo/faqs.jsonl
if ! uv run grounded-faq-index build --input data/demo/faqs.jsonl; then
  uv run grounded-faq-index rebuild --input data/demo/faqs.jsonl
fi
echo "Starting API at http://127.0.0.1:8000/docs"
uv run grounded-faq-api
