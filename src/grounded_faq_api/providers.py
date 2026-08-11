"""Provider adapters and versioned Chroma retrieval."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Any, cast

import httpx
from openai import AsyncOpenAI

from .domain import Embedder, IndexManifest, Message, Source


class ProviderError(RuntimeError):
    def __init__(self, code: str, message: str, *, timeout: bool = False) -> None:
        self.code = code
        self.message = message
        self.timeout = timeout
        super().__init__(message)


class OllamaProvider:
    def __init__(
        self, base_url: str, timeout_seconds: float, chat_model: str, embedding_model: str
    ) -> None:
        self.base_url = base_url.rstrip("/").removesuffix("/v1")
        self.timeout = httpx.Timeout(timeout_seconds)
        self.chat_model = chat_model
        self.embedding_model = embedding_model

    async def health(self) -> list[str]:
        try:
            async with httpx.AsyncClient(base_url=self.base_url, timeout=5.0) as client:
                response = await client.get("/api/tags")
                response.raise_for_status()
                payload = response.json()
        except httpx.TimeoutException as error:
            raise ProviderError(
                "ollama_timeout", "The local model server timed out.", timeout=True
            ) from error
        except (httpx.HTTPError, ValueError) as error:
            raise ProviderError(
                "ollama_unavailable", "The local model server is unavailable."
            ) from error
        names = {
            str(value)
            for model in payload.get("models", [])
            if isinstance(model, dict)
            for value in (model.get("name"), model.get("model"))
            if value
        }
        missing = []
        if self.chat_model not in names:
            missing.append("CHAT_MODEL")
        if self.embedding_model not in names:
            missing.append("EMBEDDING_MODEL")
        return missing

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        try:
            async with httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout) as client:
                response = await client.post(
                    "/api/embed", json={"model": self.embedding_model, "input": list(texts)}
                )
                response.raise_for_status()
                values = response.json().get("embeddings")
        except httpx.TimeoutException as error:
            raise ProviderError(
                "embedding_timeout", "The embedding provider timed out.", timeout=True
            ) from error
        except (httpx.HTTPError, ValueError, TypeError) as error:
            raise ProviderError("embedding_failure", "The embedding provider failed.") from error
        if not isinstance(values, list) or len(values) != len(texts):
            raise ProviderError(
                "embedding_failure", "The embedding provider returned invalid vectors."
            )
        return [[float(item) for item in vector] for vector in values]

    async def stream(
        self,
        *,
        system: str,
        history: Sequence[Message],
        question: str,
        safety_identifier: str | None = None,
    ) -> AsyncIterator[str]:
        del safety_identifier
        messages = [
            {"role": "system", "content": system},
            *({"role": item.role, "content": item.content} for item in history),
            {"role": "user", "content": question},
        ]
        try:
            async with httpx.AsyncClient(base_url=self.base_url, timeout=self.timeout) as client:
                async with client.stream(
                    "POST",
                    "/api/chat",
                    json={
                        "model": self.chat_model,
                        "messages": messages,
                        "stream": True,
                        "think": False,
                        "options": {"temperature": 0},
                    },
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        payload = json.loads(line)
                        message = payload.get("message", {})
                        text = message.get("content") if isinstance(message, dict) else None
                        if text:
                            yield str(text)
        except asyncio.CancelledError:
            raise
        except httpx.TimeoutException as error:
            raise ProviderError(
                "generation_timeout", "The answer provider timed out.", timeout=True
            ) from error
        except (httpx.HTTPError, ValueError, TypeError) as error:
            raise ProviderError("generation_failure", "The answer provider failed.") from error


class OpenAIEmbeddingProvider:
    def __init__(self, api_key: str, model: str, timeout_seconds: float) -> None:
        self.client = AsyncOpenAI(api_key=api_key, timeout=timeout_seconds, max_retries=2)
        self.model = model

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        try:
            result = await self.client.embeddings.create(model=self.model, input=list(texts))
            return [list(map(float, item.embedding)) for item in result.data]
        except TimeoutError as error:
            raise ProviderError(
                "embedding_timeout", "The embedding provider timed out.", timeout=True
            ) from error
        except Exception as error:
            raise ProviderError("embedding_failure", "The embedding provider failed.") from error


class OpenAIAnswerProvider:
    def __init__(
        self, api_key: str, model: str, timeout_seconds: float, max_output_tokens: int
    ) -> None:
        self.client = AsyncOpenAI(api_key=api_key, timeout=timeout_seconds, max_retries=2)
        self.model = model
        self.max_output_tokens = max_output_tokens

    async def stream(
        self, *, system: str, history: Sequence[Message], question: str, safety_identifier: str
    ) -> AsyncIterator[str]:
        input_items: list[dict[str, str]] = [
            {"role": "developer", "content": system},
            *({"role": item.role, "content": item.content} for item in history),
            {"role": "user", "content": question},
        ]
        try:
            stream = await self.client.responses.create(
                model=self.model,
                input=cast(Any, input_items),
                max_output_tokens=self.max_output_tokens,
                safety_identifier=safety_identifier,
                stream=True,
            )
            async for event in stream:
                if event.type == "response.output_text.delta":
                    yield event.delta
        except TimeoutError as error:
            raise ProviderError(
                "generation_timeout", "The answer provider timed out.", timeout=True
            ) from error
        except Exception as error:
            raise ProviderError("generation_failure", "The answer provider failed.") from error


class DeterministicEmbedder:
    """Small deterministic fake used by tests and CI."""

    def __init__(self, dimensions: int = 32) -> None:
        self.dimensions = dimensions

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.casefold().encode()).digest()
            vectors.append([digest[index % len(digest)] / 255 for index in range(self.dimensions)])
        return vectors


class DeterministicAnswerGenerator:
    def __init__(self, answer: str = "테스트 응답입니다.") -> None:
        self.answer = answer
        self.calls: list[dict[str, object]] = []

    async def stream(
        self, *, system: str, history: Sequence[Message], question: str, safety_identifier: str
    ) -> AsyncIterator[str]:
        self.calls.append(
            {
                "system": system,
                "history": list(history),
                "question": question,
                "safety_identifier": safety_identifier,
            }
        )
        for token in self.answer.split(" "):
            yield token + " "


class ChromaRetriever:
    def __init__(
        self, *, path: Path, embedder: Embedder, provider: str, embedding_model: str
    ) -> None:
        self.path = path
        self.embedder = embedder
        self.provider = provider
        self.embedding_model = embedding_model

    async def search(self, query: str, limit: int) -> Sequence[Source]:
        vector = (await self.embedder.embed([query]))[0]
        return await asyncio.to_thread(self._search_sync, vector, limit)

    def _active_manifest(self) -> tuple[IndexManifest, Path]:
        manifest_path = self.path / "current.json"
        try:
            manifest = IndexManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ProviderError("index_unavailable", "The FAQ index is unavailable.") from error
        if manifest.provider != self.provider or manifest.embedding_model != self.embedding_model:
            raise ProviderError("index_incompatible", "The FAQ index needs to be rebuilt.")
        index_path = self.path / manifest.index_id
        if not (index_path / "chroma.sqlite3").is_file():
            raise ProviderError("index_unavailable", "The FAQ index is unavailable.")
        return manifest, index_path

    def _search_sync(self, vector: list[float], limit: int) -> list[Source]:
        import chromadb

        manifest, index_path = self._active_manifest()
        client = chromadb.PersistentClient(path=str(index_path))
        try:
            collection = client.get_collection(manifest.collection)
            result = collection.query(
                query_embeddings=[vector],
                n_results=limit,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as error:
            raise ProviderError(
                "retrieval_failure", "The FAQ index could not be queried."
            ) from error
        ids = result["ids"][0] if result["ids"] else []
        documents = result["documents"][0] if result["documents"] else []
        metadata = result["metadatas"][0] if result["metadatas"] else []
        distances = result["distances"][0] if result["distances"] else []
        return [
            Source(
                id=str(faq_id),
                question=str(question),
                answer=str(item.get("answer", "")),
                answer_excerpt=str(item.get("answer", ""))[:320],
                similarity=max(0, min(1, 1 - float(distance))),
            )
            for faq_id, question, item, distance in zip(
                ids, documents, metadata, distances, strict=True
            )
        ]


def safety_identifier(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:32]


def index_is_ready(path: Path, embedding_model: str, provider: str) -> bool:
    try:
        manifest = IndexManifest.model_validate_json(
            (path / "current.json").read_text(encoding="utf-8")
        )
        index_path = path / manifest.index_id
        if (
            manifest.schema_version != 1
            or manifest.metric != "cosine"
            or manifest.embedding_model != embedding_model
            or manifest.provider != provider
            or not (index_path / "chroma.sqlite3").is_file()
        ):
            return False
        import chromadb

        collection = chromadb.PersistentClient(path=str(index_path)).get_collection(
            manifest.collection
        )
        return collection.count() == manifest.record_count
    except Exception:
        return False


async def provider_missing(settings: Any) -> list[str]:
    if settings.ai_provider == "openai":
        return [] if settings.is_provider_configured else ["OPENAI_API_KEY"]
    try:
        return await OllamaProvider(
            settings.ollama_base_url,
            settings.provider_timeout_seconds,
            settings.resolved_chat_model,
            settings.resolved_embedding_model,
        ).health()
    except ProviderError as error:
        return ["OLLAMA_SERVER"] if error.code == "ollama_unavailable" else ["OLLAMA_SERVER"]


def activate_index(staging: Path, target: Path, pointer: Path, manifest: IndexManifest) -> None:
    """Atomically publish a completed index and preserve one previous version."""
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging, target)
    temporary = pointer.with_suffix(".tmp")
    temporary.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    os.replace(temporary, pointer)


def cleanup_index_versions(root: Path, current_id: str) -> None:
    versions = sorted(
        (
            item
            for item in root.iterdir()
            if item.is_dir() and not item.name.startswith(".staging-")
        ),
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    for old in versions[2:]:
        if old.name != current_id:
            shutil.rmtree(old, ignore_errors=True)
