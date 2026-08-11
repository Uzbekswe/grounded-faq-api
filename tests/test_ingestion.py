import json

import pytest

from grounded_faq_api.domain import Source
from grounded_faq_api.config import Settings
from grounded_faq_api.ingestion import (
    DatasetError,
    IndexCompatibilityError,
    build_index,
    evaluate_retrieval,
    evaluate_file,
    build_from_file,
    prepare_records,
    read_source_jsonl,
    read_canonical_jsonl,
    write_jsonl,
)
from grounded_faq_api.providers import DeterministicEmbedder, index_is_ready


def test_prepare_records_normalizes_and_generates_stable_hashes(tmp_path):
    records = prepare_records(
        [
            {
                "question": "  배송은  언제? ",
                "answer": "  내일 입니다. ",
                "language": "ko",
                "category": "shipping",
            }
        ]
    )
    assert records[0].question == "배송은 언제?"
    assert len(records[0].id) == 16
    output = tmp_path / "faq.jsonl"
    digest = write_jsonl(records, output)
    assert len(digest) == 64
    assert read_canonical_jsonl(output) == records


def test_prepare_rejects_empty_and_duplicate_content():
    with pytest.raises(DatasetError, match="non-empty"):
        prepare_records([{"question": "", "answer": "answer"}])
    with pytest.raises(DatasetError, match="duplicate"):
        prepare_records(
            [
                {"question": "Q", "answer": "A", "language": "en"},
                {"question": "Q", "answer": "A", "language": "en"},
            ]
        )
    with pytest.raises(DatasetError, match="no FAQ"):
        prepare_records([])


def test_source_reader_and_canonical_hash_validation(tmp_path):
    invalid = tmp_path / "invalid.jsonl"
    invalid.write_text("not-json\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="valid JSON"):
        read_source_jsonl(invalid)
    records = prepare_records([{"question": "Q", "answer": "A"}])
    output = tmp_path / "canonical.jsonl"
    write_jsonl(records, output)
    output.write_text(
        output.read_text().replace(records[0].content_hash, "0" * 64), encoding="utf-8"
    )
    with pytest.raises(DatasetError, match="stable content hash"):
        read_canonical_jsonl(output)


def test_source_reader_rejects_non_object_and_detects_language(tmp_path):
    invalid = tmp_path / "invalid.jsonl"
    invalid.write_text("[]\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="JSON object"):
        read_source_jsonl(invalid)
    records = prepare_records([{"question": "배송 질문", "answer": "답변"}])
    assert records[0].language == "ko"
    blank = tmp_path / "blank.jsonl"
    blank.write_text("\n", encoding="utf-8")
    assert read_source_jsonl(blank) == []


def test_canonical_reader_rejects_empty_and_duplicate_ids(tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="no FAQ"):
        read_canonical_jsonl(empty)
    records = prepare_records(
        [
            {"question": "Q1", "answer": "A1", "language": "en"},
            {"question": "Q2", "answer": "A2", "language": "en"},
        ]
    )
    duplicate = tmp_path / "duplicate.jsonl"
    duplicate.write_text(
        records[0].model_dump_json() + "\n" + records[0].model_dump_json() + "\n", encoding="utf-8"
    )
    with pytest.raises(DatasetError, match="duplicate"):
        read_canonical_jsonl(duplicate)


@pytest.mark.asyncio
async def test_build_from_file_uses_local_embedder(monkeypatch, tmp_path):
    import grounded_faq_api.ingestion as ingestion

    records = prepare_records([{"question": "Q", "answer": "A", "language": "en"}])
    dataset = tmp_path / "dataset.jsonl"
    write_jsonl(records, dataset)
    settings = Settings(
        ai_provider="ollama",
        embedding_model="fake",
        chroma_path=tmp_path / "index",
        database_url=f"sqlite:///{tmp_path / 'db.sqlite'}",
    )
    monkeypatch.setattr(ingestion, "get_settings", lambda: settings)
    monkeypatch.setattr(ingestion, "OllamaProvider", lambda *args: DeterministicEmbedder(8))
    manifest = await build_from_file(dataset)
    assert manifest.embedding_model == "fake"


@pytest.mark.asyncio
async def test_openai_file_operations_require_key(monkeypatch, tmp_path):
    import grounded_faq_api.ingestion as ingestion

    records = prepare_records([{"question": "Q", "answer": "A", "language": "en"}])
    dataset = tmp_path / "dataset.jsonl"
    write_jsonl(records, dataset)
    settings = Settings(
        ai_provider="openai",
        chroma_path=tmp_path / "index",
        database_url=f"sqlite:///{tmp_path / 'db.sqlite'}",
    )
    monkeypatch.setattr(ingestion, "get_settings", lambda: settings)
    with pytest.raises(DatasetError, match="OPENAI_API_KEY"):
        await build_from_file(dataset)
    with pytest.raises(DatasetError, match="OPENAI_API_KEY"):
        await evaluate_file(tmp_path / "missing-eval.json")


@pytest.mark.asyncio
async def test_evaluate_file_uses_configured_retriever(monkeypatch, tmp_path):
    import grounded_faq_api.ingestion as ingestion

    evaluation = tmp_path / "eval.json"
    evaluation.write_text(
        json.dumps([{"query": "Q", "relevant_ids": ["match-12345678"]}]), encoding="utf-8"
    )
    settings = Settings(
        ai_provider="ollama",
        embedding_model="fake",
        chroma_path=tmp_path / "index",
        database_url=f"sqlite:///{tmp_path / 'db.sqlite'}",
    )

    class FakeRetriever:
        async def search(self, query, limit):
            return [Source(id="match-12345678", question=query, answer_excerpt="A", similarity=0.9)]

    monkeypatch.setattr(ingestion, "get_settings", lambda: settings)
    monkeypatch.setattr(ingestion, "OllamaProvider", lambda *args: DeterministicEmbedder(8))
    monkeypatch.setattr(ingestion, "ChromaRetriever", lambda **kwargs: FakeRetriever())
    result = await evaluate_file(evaluation)
    assert result["recall_at_k"] == 1


@pytest.mark.asyncio
async def test_evaluation_uses_exact_ids_and_oos_cases():
    class FakeRetriever:
        async def search(self, query, limit):
            return [Source(id="match-12345678", question=query, answer_excerpt="A", similarity=0.9)]

    metrics = await evaluate_retrieval(
        [
            {"query": "Q", "relevant_ids": ["match-12345678"]},
            {"query": "irrelevant", "expected_no_match": True},
        ],
        FakeRetriever(),
        3,
    )
    assert metrics["recall_at_k"] == 1
    assert metrics["mrr"] == 1
    assert metrics["out_of_scope_accuracy"] == 0


def test_demo_data_has_the_locked_shape():
    rows = [
        json.loads(line) for line in open("data/demo/faqs.jsonl", encoding="utf-8") if line.strip()
    ]
    assert len(rows) == 48
    assert sum(row["language"] == "ko" for row in rows) == 24
    assert sum(row["language"] == "en" for row in rows) == 24
    assert {row["source"] for row in rows} == {"synthetic-ecommerce"}


@pytest.mark.asyncio
async def test_index_build_is_atomic_and_requires_explicit_rebuild(tmp_path):
    records = prepare_records(
        [{"question": "Q", "answer": "A", "language": "en", "category": "general"}]
    )
    root = tmp_path / "index"
    await build_index(
        records,
        data_sha256="a" * 64,
        root=root,
        provider="ollama",
        embedding_model="fake",
        embedder=DeterministicEmbedder(8),
    )
    assert index_is_ready(root, "fake", "ollama")


@pytest.mark.asyncio
async def test_index_reuses_matching_manifest_and_rejects_inconsistent_vectors(tmp_path):
    records = prepare_records([{"question": "Q", "answer": "A", "language": "en"}])
    root = tmp_path / "index"
    first = await build_index(
        records,
        data_sha256="a" * 64,
        root=root,
        provider="ollama",
        embedding_model="fake",
        embedder=DeterministicEmbedder(8),
    )
    same = await build_index(
        records,
        data_sha256="a" * 64,
        root=root,
        provider="ollama",
        embedding_model="fake",
        embedder=DeterministicEmbedder(8),
    )
    assert first.index_id == same.index_id

    class Inconsistent:
        async def embed(self, texts):
            return [[1.0], [1.0, 2.0]]

    with pytest.raises(Exception, match="dimensions"):
        await build_index(
            records * 2,
            data_sha256="c" * 64,
            root=root,
            provider="ollama",
            embedding_model="other",
            embedder=Inconsistent(),
            rebuild=True,
        )
    with pytest.raises(IndexCompatibilityError):
        await build_index(
            records,
            data_sha256="b" * 64,
            root=root,
            provider="ollama",
            embedding_model="fake",
            embedder=DeterministicEmbedder(8),
        )
    rebuilt = await build_index(
        records,
        data_sha256="b" * 64,
        root=root,
        provider="ollama",
        embedding_model="fake",
        embedder=DeterministicEmbedder(8),
        rebuild=True,
    )
    assert rebuilt.dataset_sha256 == "b" * 64
    assert index_is_ready(root, "fake", "ollama")
