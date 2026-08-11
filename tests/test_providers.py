import hashlib
from types import SimpleNamespace

import pytest

import grounded_faq_api.providers as providers
from grounded_faq_api.ingestion import build_index, prepare_records
from grounded_faq_api.providers import (
    DeterministicAnswerGenerator,
    DeterministicEmbedder,
    OllamaProvider,
    OpenAIAnswerProvider,
    OpenAIEmbeddingProvider,
    ProviderError,
    ChromaRetriever,
    safety_identifier,
)


@pytest.mark.asyncio
async def test_deterministic_providers_are_repeatable():
    embedder = DeterministicEmbedder(8)
    first = await embedder.embed(["same", "other"])
    assert first == await embedder.embed(["same", "other"])
    generator = DeterministicAnswerGenerator("one two")
    chunks = [
        chunk
        async for chunk in generator.stream(
            system="system", history=[], question="Q", safety_identifier="id"
        )
    ]
    assert "".join(chunks).strip() == "one two"
    assert generator.calls[0]["question"] == "Q"
    assert safety_identifier("token") == hashlib.sha256(b"token").hexdigest()[:32]


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class FakeStreamResponse(FakeResponse):
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def aiter_lines(self):
        yield '{"message":{"content":"hello"}}'
        yield '{"message":{"content":" world"}}'


class FakeHTTPClient:
    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return None

    async def get(self, path):
        return FakeResponse({"models": [{"name": "chat"}, {"name": "embed"}]})

    async def post(self, path, json):
        return FakeResponse({"embeddings": [[1.0, 2.0] for _ in json["input"]]})

    def stream(self, *args, **kwargs):
        return FakeStreamResponse({})


@pytest.mark.asyncio
async def test_ollama_adapter_health_embeddings_and_stream(monkeypatch):
    monkeypatch.setattr(providers.httpx, "AsyncClient", FakeHTTPClient)
    provider = OllamaProvider("http://ollama", 2, "chat", "embed")
    assert await provider.health() == []
    assert await provider.embed(["a", "b"]) == [[1.0, 2.0], [1.0, 2.0]]
    chunks = [chunk async for chunk in provider.stream(system="s", history=[], question="q")]
    assert chunks == ["hello", " world"]


@pytest.mark.asyncio
async def test_ollama_adapter_reports_missing_models_and_bad_vectors(monkeypatch):
    class MissingClient(FakeHTTPClient):
        async def get(self, path):
            return FakeResponse({"models": []})

        async def post(self, path, json):
            return FakeResponse({"embeddings": []})

    monkeypatch.setattr(providers.httpx, "AsyncClient", MissingClient)
    provider = OllamaProvider("http://ollama", 2, "chat", "embed")
    assert await provider.health() == ["CHAT_MODEL", "EMBEDDING_MODEL"]
    with pytest.raises(ProviderError, match="invalid vectors"):
        await provider.embed(["a"])


@pytest.mark.asyncio
async def test_ollama_adapter_maps_transport_failures(monkeypatch):
    class BrokenClient(FakeHTTPClient):
        async def get(self, path):
            raise providers.httpx.TimeoutException("timeout")

        async def post(self, path, json):
            raise providers.httpx.HTTPError("offline")

        def stream(self, *args, **kwargs):
            class BrokenStream:
                async def __aenter__(self):
                    raise providers.httpx.HTTPError("offline")

                async def __aexit__(self, *args):
                    return None

            return BrokenStream()

    monkeypatch.setattr(providers.httpx, "AsyncClient", BrokenClient)
    provider = OllamaProvider("http://ollama", 2, "chat", "embed")
    with pytest.raises(ProviderError, match="timed out"):
        await provider.health()
    with pytest.raises(ProviderError, match="embedding provider failed"):
        await provider.embed(["a"])
    with pytest.raises(ProviderError, match="answer provider failed"):
        [chunk async for chunk in provider.stream(system="s", history=[], question="q")]


@pytest.mark.asyncio
async def test_ollama_timeout_paths(monkeypatch):
    class TimeoutClient(FakeHTTPClient):
        async def get(self, path):
            raise providers.httpx.HTTPError("offline")

        async def post(self, path, json):
            raise providers.httpx.TimeoutException("timeout")

        def stream(self, *args, **kwargs):
            class TimeoutStream:
                async def __aenter__(self):
                    raise providers.httpx.TimeoutException("timeout")

                async def __aexit__(self, *args):
                    return None

            return TimeoutStream()

    monkeypatch.setattr(providers.httpx, "AsyncClient", TimeoutClient)
    provider = OllamaProvider("http://ollama", 2, "chat", "embed")
    with pytest.raises(ProviderError, match="unavailable"):
        await provider.health()
    with pytest.raises(ProviderError, match="timed out"):
        await provider.embed(["a"])
    with pytest.raises(ProviderError, match="timed out"):
        [chunk async for chunk in provider.stream(system="s", history=[], question="q")]


@pytest.mark.asyncio
async def test_openai_adapters_translate_responses(monkeypatch):
    class Responses:
        async def create(self, **kwargs):
            class Stream:
                def __aiter__(self):
                    return self

                async def __anext__(self):
                    if hasattr(self, "sent"):
                        raise StopAsyncIteration
                    self.sent = True
                    return SimpleNamespace(type="response.output_text.delta", delta="answer")

            return Stream()

    class Embeddings:
        async def create(self, **kwargs):
            return SimpleNamespace(
                data=[SimpleNamespace(embedding=[1, 2, 3]) for _ in kwargs["input"]]
            )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.responses = Responses()
            self.embeddings = Embeddings()

    monkeypatch.setattr(providers, "AsyncOpenAI", FakeOpenAI)
    embedder = OpenAIEmbeddingProvider("key", "embed", 2)
    assert await embedder.embed(["one"]) == [[1.0, 2.0, 3.0]]
    generator = OpenAIAnswerProvider("key", "chat", 2, 20)
    assert [
        chunk
        async for chunk in generator.stream(
            system="s", history=[], question="q", safety_identifier="id"
        )
    ] == ["answer"]


@pytest.mark.asyncio
async def test_openai_adapters_map_failures(monkeypatch):
    class BrokenOpenAI:
        def __init__(self, **kwargs):
            self.responses = self
            self.embeddings = self

        async def create(self, **kwargs):
            raise RuntimeError("offline")

    monkeypatch.setattr(providers, "AsyncOpenAI", BrokenOpenAI)
    with pytest.raises(ProviderError, match="embedding provider failed"):
        await OpenAIEmbeddingProvider("key", "embed", 2).embed(["q"])
    generator = OpenAIAnswerProvider("key", "chat", 2, 20)
    with pytest.raises(ProviderError, match="answer provider failed"):
        [
            chunk
            async for chunk in generator.stream(
                system="s", history=[], question="q", safety_identifier="id"
            )
        ]


@pytest.mark.asyncio
async def test_chroma_retriever_reads_active_manifest(tmp_path):
    records = prepare_records(
        [{"question": "shipping", "answer": "three days", "language": "en", "category": "shipping"}]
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
    retriever = ChromaRetriever(
        path=root, embedder=DeterministicEmbedder(8), provider="ollama", embedding_model="fake"
    )
    results = await retriever.search("shipping", 1)
    assert len(results) == 1
    assert results[0].question == "shipping"


@pytest.mark.asyncio
async def test_chroma_retriever_rejects_missing_index(tmp_path):
    retriever = ChromaRetriever(
        path=tmp_path / "index",
        embedder=DeterministicEmbedder(8),
        provider="ollama",
        embedding_model="fake",
    )
    with pytest.raises(ProviderError, match="unavailable"):
        await retriever.search("Q", 1)


@pytest.mark.asyncio
async def test_provider_missing_codes_and_incompatible_manifest(tmp_path, monkeypatch):
    from grounded_faq_api.config import Settings

    openai = Settings(
        ai_provider="openai",
        openai_api_key="key",
        database_url=f"sqlite:///{tmp_path / 'db.sqlite'}",
    )
    assert await providers.provider_missing(openai) == []
    missing = Settings(
        ai_provider="openai", database_url=f"sqlite:///{tmp_path / 'missing.sqlite'}"
    )
    assert await providers.provider_missing(missing) == ["OPENAI_API_KEY"]
    root = tmp_path / "index"
    root.mkdir()
    (root / "current.json").write_text(
        '{"schema_version":1,"dataset_sha256":"'
        + "a" * 64
        + '","embedding_model":"other","provider":"ollama","metric":"cosine","record_count":1,"embedding_dimension":8,"index_id":"index-12345678"}',
        encoding="utf-8",
    )
    retriever = ChromaRetriever(
        path=root, embedder=DeterministicEmbedder(8), provider="ollama", embedding_model="fake"
    )
    with pytest.raises(ProviderError, match="needs to be rebuilt"):
        await retriever.search("Q", 1)


def test_provider_errors_have_safe_shape():
    error = ProviderError("provider_failure", "safe message", timeout=True)
    assert error.code == "provider_failure"
    assert error.timeout
