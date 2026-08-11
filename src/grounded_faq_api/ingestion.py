"""Canonical JSONL preparation, atomic Chroma indexing, and retrieval evaluation."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import tempfile
import uuid
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Literal

from .config import get_settings
from .domain import FAQRecord, IndexManifest, Retriever
from .providers import (
    ChromaRetriever,
    OllamaProvider,
    OpenAIEmbeddingProvider,
    ProviderError,
    activate_index,
    cleanup_index_versions,
)

SCHEMA_VERSION = 1
DEFAULT_DATASET = Path("data/demo/faqs.jsonl")
DEFAULT_EVAL = Path("data/demo/eval.json")
MAX_DATASET_BYTES = 25 * 1024 * 1024


class DatasetError(ValueError):
    """Input data is invalid or unsafe for indexing."""


class IndexCompatibilityError(ValueError):
    """The active index cannot satisfy the requested immutable contract."""


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def content_hash(question: str, answer: str, language: str) -> str:
    return hashlib.sha256(f"{language}\n{question}\n{answer}".encode()).hexdigest()


def _language(value: object, question: str) -> Literal["ko", "en"]:
    if value in {"ko", "en"}:
        return value  # type: ignore[return-value]
    if re.search(r"[가-힣]", question):
        return "ko"
    return "en"


def prepare_records(raw: Iterable[dict[str, object]]) -> list[FAQRecord]:
    records: list[FAQRecord] = []
    seen: set[str] = set()
    for item in raw:
        question = normalize_text(str(item.get("question", "")))
        answer = normalize_text(str(item.get("answer", "")))
        if not question or not answer:
            raise DatasetError("every FAQ needs a non-empty question and answer")
        language = _language(item.get("language"), question)
        category = normalize_text(str(item.get("category", "general"))) or "general"
        source = normalize_text(str(item.get("source", "synthetic-ecommerce")))
        digest = content_hash(question, answer, language)
        if digest in seen:
            raise DatasetError(f"duplicate FAQ content: {question}")
        seen.add(digest)
        records.append(
            FAQRecord(
                id=digest[:16],
                question=question,
                answer=answer,
                language=language,
                category=category,
                source=source,
                content_hash=digest,
            )
        )
    if not records:
        raise DatasetError("dataset contains no FAQ records")
    return sorted(records, key=lambda record: record.id)


def read_source_jsonl(path: Path) -> list[dict[str, object]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise DatasetError(f"cannot read dataset: {path}") from error
    values: list[dict[str, object]] = []
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as error:
            raise DatasetError(f"line {line_number} is not valid JSON") from error
        if not isinstance(item, dict):
            raise DatasetError(f"line {line_number} must be a JSON object")
        values.append(item)
    return values


def write_jsonl(records: Sequence[FAQRecord], path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = "".join(record.model_dump_json() + "\n" for record in records)
    path.write_text(serialized, encoding="utf-8")
    return hashlib.sha256(serialized.encode()).hexdigest()


def read_canonical_jsonl(path: Path) -> list[FAQRecord]:
    if path.stat().st_size > MAX_DATASET_BYTES:
        raise DatasetError(f"dataset exceeds {MAX_DATASET_BYTES} bytes")
    records = [
        FAQRecord.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if not records:
        raise DatasetError("dataset contains no FAQ records")
    for record in records:
        digest = content_hash(record.question, record.answer, record.language)
        if record.content_hash != digest or record.id != digest[:16]:
            raise DatasetError(f"record {record.id} has an invalid stable content hash")
    if len({record.id for record in records}) != len(records):
        raise DatasetError("dataset contains duplicate record IDs")
    return records


def dataset_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(64 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


async def build_index(
    records: list[FAQRecord],
    *,
    data_sha256: str,
    root: Path,
    provider: Literal["ollama", "openai"],
    embedding_model: str,
    embedder: Any,
    rebuild: bool = False,
) -> IndexManifest:
    root.mkdir(parents=True, exist_ok=True)
    pointer = root / "current.json"
    if pointer.exists() and not rebuild:
        try:
            existing = IndexManifest.model_validate_json(pointer.read_text(encoding="utf-8"))
            if (
                existing.dataset_sha256 == data_sha256
                and existing.provider == provider
                and existing.embedding_model == embedding_model
            ):
                return existing
        except ValueError:
            pass
        raise IndexCompatibilityError("active index differs; run `grounded-faq-index rebuild`")

    import chromadb

    index_id = f"index-{uuid.uuid4().hex}"
    staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=root))
    try:
        collection = chromadb.PersistentClient(path=str(staging)).create_collection(
            "faqs", metadata={"hnsw:space": "cosine"}
        )
        dimension = 0
        for offset in range(0, len(records), 64):
            batch = records[offset : offset + 64]
            vectors = await embedder.embed([record.question for record in batch])
            if len(vectors) != len(batch) or not vectors:
                raise ProviderError(
                    "embedding_failure", "The embedding provider returned invalid vectors."
                )
            dimensions = {len(vector) for vector in vectors}
            if len(dimensions) != 1:
                raise ProviderError("embedding_failure", "Embedding dimensions are inconsistent.")
            dimension = dimensions.pop()
            collection.add(
                ids=[record.id for record in batch],
                documents=[record.question for record in batch],
                embeddings=vectors,
                metadatas=[
                    {
                        "answer": record.answer,
                        "content_hash": record.content_hash,
                        "language": record.language,
                        "category": record.category,
                        "source": record.source,
                    }
                    for record in batch
                ],
            )
        manifest = IndexManifest(
            schema_version=SCHEMA_VERSION,
            dataset_sha256=data_sha256,
            embedding_model=embedding_model,
            provider=provider,
            record_count=len(records),
            embedding_dimension=dimension,
            index_id=index_id,
        )
        (staging / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        target = root / index_id
        activate_index(staging, target, pointer, manifest)
        cleanup_index_versions(root, index_id)
        return manifest
    except Exception:
        import shutil

        shutil.rmtree(staging, ignore_errors=True)
        raise


async def build_from_file(path: Path, *, rebuild: bool = False) -> IndexManifest:
    settings = get_settings()
    records = read_canonical_jsonl(path)
    if settings.ai_provider == "ollama":
        embedder = OllamaProvider(
            settings.ollama_base_url,
            settings.provider_timeout_seconds,
            settings.resolved_chat_model,
            settings.resolved_embedding_model,
        )
    else:
        if not settings.is_provider_configured:
            raise DatasetError("OPENAI_API_KEY is required for OpenAI indexing")
        embedder = OpenAIEmbeddingProvider(
            settings.provider_api_key,
            settings.resolved_embedding_model,
            settings.provider_timeout_seconds,
        )
    return await build_index(
        records,
        data_sha256=dataset_sha256(path),
        root=settings.chroma_path,
        provider=settings.ai_provider,
        embedding_model=settings.resolved_embedding_model,
        embedder=embedder,
        rebuild=rebuild,
    )


async def evaluate_retrieval(
    cases: list[dict[str, object]], retriever: Retriever, limit: int, threshold: float = 0
) -> dict[str, float]:
    if not cases:
        raise DatasetError("evaluation file must contain at least one case")
    recalls: list[float] = []
    reciprocal: list[float] = []
    oos: list[float] = []
    for case in cases:
        query = case.get("query")
        if not isinstance(query, str) or not query.strip():
            raise DatasetError("every evaluation case needs a non-empty query")
        results = [
            item for item in await retriever.search(query, limit) if item.similarity >= threshold
        ]
        if case.get("expected_no_match") is True:
            oos.append(float(not results))
            continue
        relevant = case.get("relevant_ids")
        if (
            not isinstance(relevant, list)
            or not relevant
            or not all(isinstance(item, str) for item in relevant)
        ):
            raise DatasetError("each in-scope case needs a non-empty relevant_ids list")
        ranks = [rank for rank, item in enumerate(results, 1) if item.id in relevant]
        recalls.append(float(bool(ranks)))
        reciprocal.append(1 / ranks[0] if ranks else 0)
    result = {
        "recall_at_k": sum(recalls) / len(recalls) if recalls else 0,
        "mrr": sum(reciprocal) / len(reciprocal) if reciprocal else 0,
        "cases": float(len(cases)),
    }
    if oos:
        result["out_of_scope_accuracy"] = sum(oos) / len(oos)
    return result


async def evaluate_file(path: Path) -> dict[str, float]:
    settings = get_settings()
    if settings.ai_provider == "ollama":
        embedder = OllamaProvider(
            settings.ollama_base_url,
            settings.provider_timeout_seconds,
            settings.resolved_chat_model,
            settings.resolved_embedding_model,
        )
    else:
        if not settings.is_provider_configured:
            raise DatasetError("OPENAI_API_KEY is required for OpenAI evaluation")
        embedder = OpenAIEmbeddingProvider(
            settings.provider_api_key,
            settings.resolved_embedding_model,
            settings.provider_timeout_seconds,
        )
    retriever = ChromaRetriever(
        path=settings.chroma_path,
        embedder=embedder,
        provider=settings.ai_provider,
        embedding_model=settings.resolved_embedding_model,
    )
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, list) or not all(isinstance(item, dict) for item in values):
        raise DatasetError("evaluation file must be a JSON list")
    return await evaluate_retrieval(
        values, retriever, settings.top_k, settings.similarity_threshold
    )


def main() -> None:  # pragma: no cover - exercised through the installed CLI
    parser = argparse.ArgumentParser(
        description="Prepare, index, and evaluate canonical FAQ JSONL."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("input", type=Path)
    prepare.add_argument("--output", type=Path, required=True)
    validate = commands.add_parser("validate")
    validate.add_argument("input", type=Path)
    for name in ("build", "rebuild"):
        index = commands.add_parser(name)
        index.add_argument("--input", type=Path, default=DEFAULT_DATASET)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("input", type=Path, default=DEFAULT_EVAL)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            digest = write_jsonl(prepare_records(read_source_jsonl(args.input)), args.output)
            print(f"Wrote canonical dataset to {args.output} (sha256={digest})")
        elif args.command == "validate":
            records = read_canonical_jsonl(args.input)
            print(f"Validated {len(records)} FAQ records")
        elif args.command in {"build", "rebuild"}:
            manifest = asyncio.run(build_from_file(args.input, rebuild=args.command == "rebuild"))
            print(manifest.model_dump_json(indent=2))
        else:
            print(json.dumps(asyncio.run(evaluate_file(args.input)), ensure_ascii=False, indent=2))
    except (
        DatasetError,
        IndexCompatibilityError,
        ProviderError,
        FileNotFoundError,
        ValueError,
    ) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    main()
