"""Validated domain models and dependency inversion boundaries."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from datetime import datetime
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

Language = Literal["ko", "en"]
ProviderName = Literal["ollama", "openai"]


class FAQRecord(BaseModel):
    id: str = Field(min_length=8, max_length=128)
    question: str = Field(min_length=1, max_length=2_000)
    answer: str = Field(min_length=1, max_length=20_000)
    language: Language
    category: str = Field(min_length=1, max_length=80)
    source: str = Field(default="synthetic-ecommerce", min_length=1, max_length=80)
    content_hash: str = Field(min_length=64, max_length=64)


class Source(BaseModel):
    id: str
    question: str
    answer_excerpt: str
    answer: str = Field(default="", exclude=True, repr=False)
    similarity: float = Field(ge=0, le=1)


class Message(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime
    retrieval_query: str | None = None
    sources: list[Source] = Field(default_factory=list)


class Session(BaseModel):
    id: str
    created_at: datetime
    expires_at: datetime


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    message: str = Field(min_length=1, max_length=2_000, examples=["배송은 며칠 걸리나요?"])


class ChatResponse(BaseModel):
    message_id: str
    answer: str
    sources: list[Source]
    out_of_scope: bool


class HistoryPage(BaseModel):
    items: list[Message]
    next_cursor: str | None = None


class IndexManifest(BaseModel):
    schema_version: int = 1
    dataset_sha256: str = Field(min_length=64, max_length=64)
    embedding_model: str
    provider: ProviderName
    metric: Literal["cosine"] = "cosine"
    record_count: int = Field(ge=1)
    embedding_dimension: int = Field(ge=1)
    index_id: str = Field(min_length=8)
    collection: str = "faqs"


class StreamEvent(BaseModel):
    event: Literal["sources", "delta", "completed", "error"]
    data: dict[str, object]


class Retriever(Protocol):
    async def search(self, query: str, limit: int) -> Sequence[Source]: ...


class Embedder(Protocol):
    async def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class AnswerGenerator(Protocol):
    def stream(
        self, *, system: str, history: Sequence[Message], question: str, safety_identifier: str
    ) -> AsyncIterator[str]: ...


class QueryRewriter(Protocol):
    async def rewrite(self, question: str, history: Sequence[Message]) -> str: ...


class ConversationStore(Protocol):
    def create_session(self) -> tuple[str, Session]: ...
    def get_session(self, token: str) -> Session | None: ...
    def delete_session(self, token: str) -> bool: ...
    def messages(self, token: str, limit: int) -> list[Message]: ...
    def history_page(self, token: str, limit: int, cursor: str | None) -> HistoryPage: ...
    def save_message(self, token: str, message: Message) -> bool: ...
    def rate_limit_ok(self, token: str, limit: int) -> bool: ...
    def health_check(self) -> bool: ...
