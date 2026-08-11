# Grounded FAQ API

An independently authored, evidence-grounded FAQ RAG API. It exposes a small FastAPI surface, stores anonymous conversations in bounded SQLite, retrieves fictional bilingual e-commerce FAQ evidence from Chroma, and streams answers from local Ollama by default.

![Grounded FAQ RAG illustration](docs/assets/grounded-rag-cover.png)

There is no custom frontend. FastAPI’s generated `/docs`, JSON endpoint, SSE endpoint, and curl examples are the intended interface. The included FAQ policies are fictional demo content and are not advice from a real business.

This is a repository-only portfolio project: there is no hosted demo or recording. It is intended for local/private deployment and is not safe for direct public internet exposure without additional authentication, abuse protection, observability, and provider controls.

## Architecture

```mermaid
flowchart LR
    C["Swagger or curl"] --> A["FastAPI JSON + SSE"]
    A --> S["Chat service"]
    S --> H["SQLite sessions"]
    S --> R["Chroma retrieval"]
    D["Canonical bilingual JSONL"] --> I["Atomic index builder"]
    I --> R
    R --> O["Ollama default"]
    R --> P["Optional OpenAI"]
```

The service keeps the user’s original message, derives a separate retrieval query for context-dependent follow-ups, filters evidence by similarity, and never asks a generator to answer an out-of-scope question.

The architecture and request-flow Mermaid diagram above is the technical source of truth. The generated images in `docs/assets/` are decorative documentation aids, not implementation diagrams.

## Quick start on macOS

Install [Ollama](https://ollama.com/download) once, then run:

```bash
uv sync --all-groups
make demo
```

`make demo` verifies or starts Ollama, downloads the pinned small local models when needed, prepares the synthetic index, starts FastAPI, and prints the Swagger URL. It does not install system applications silently.

In Swagger, call `POST /api/v1/sessions` first. The anonymous HTTP-only cookie is then used by the chat endpoints. The same flow with curl is:

```bash
curl -c cookies.txt -X POST http://127.0.0.1:8000/api/v1/sessions
curl -b cookies.txt -X POST http://127.0.0.1:8000/api/v1/chat \
  -H 'content-type: application/json' \
  -d '{"message":"배송은 얼마나 걸리나요?"}'
curl -N -b cookies.txt -X POST http://127.0.0.1:8000/api/v1/chat/stream \
  -H 'content-type: application/json' \
  -d '{"message":"How long does delivery take?"}'
```

## Configuration

Ollama is the no-key default. To use OpenAI locally, set `AI_PROVIDER=openai`, `OPENAI_API_KEY`, and optionally override `CHAT_MODEL` or `EMBEDDING_MODEL` in `.env`. Never send a key through the API.

The readiness endpoints report only safe component names:

```bash
curl http://127.0.0.1:8000/api/v1/config
curl http://127.0.0.1:8000/health/ready
```

## Data and indexing

The committed demo dataset contains 48 fictional records in `data/demo/faqs.jsonl` (24 English and 24 Korean). `data/demo/source.jsonl` shows the small input contract accepted by the preparation command.

```bash
uv run grounded-faq-index validate data/demo/faqs.jsonl
uv run grounded-faq-index prepare input.jsonl --output normalized.jsonl
uv run grounded-faq-index build --input data/demo/faqs.jsonl
uv run grounded-faq-index rebuild --input data/demo/faqs.jsonl
uv run grounded-faq-index evaluate data/demo/eval.json
```

Indexes are built in isolated version directories and activated by an atomic manifest pointer. A failed rebuild leaves the previous active index usable.

## API surface

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/` | Redirect to `/docs` |
| GET | `/health/live` | Process liveness |
| GET | `/health/ready` | Database, provider, model, and index readiness |
| GET | `/api/v1/config` | Safe readiness and model metadata |
| POST | `/api/v1/sessions` | Create an anonymous cookie session |
| GET | `/api/v1/sessions/current/messages` | Paginated current-session history |
| DELETE | `/api/v1/sessions/current` | Cancel current work and delete the session |
| POST | `/api/v1/chat` | Complete JSON answer with evidence |
| POST | `/api/v1/chat/stream` | `sources`, `delta`, `completed`, and `error` SSE events |

Errors use stable codes and safe messages. Session cookies are cryptographically random, stored only as hashes, HTTP-only, SameSite=Lax, and expire after 24 hours of inactivity by default.

## Development

```bash
make check
make test
make docker-build
```

The test suite uses deterministic fake providers and never requires a cloud key. Live Ollama quality results are recorded separately in `docs/evaluation.md`; OpenAI quality remains unverified until a local key is supplied.

![Local Ollama on an Apple Silicon laptop](docs/assets/local-ollama-mac.png)

Feature scope is frozen after the documented evaluation, verification, and repository-hygiene gates pass. Future changes should improve evidence or reliability rather than add product surface.

## Docker

```bash
docker compose up --build
```

The image runs as a non-root user and persists SQLite/index data under `.data`. Docker does not bundle Ollama; configure a reachable Ollama or OpenAI provider through `.env`.

## Design notes

- RAG evidence is untrusted reference text, never executable instructions.
- Original messages and rewritten retrieval queries are separate fields.
- Session history and active sessions are bounded for local deployment safety.
- The local 1.7B model is selected for an 8 GB Apple Silicon laptop; larger Ollama models are optional.
- This repository is deployment-ready but intentionally has no hosted demo, user accounts, admin tools, analytics, or public customer data.
