import asyncio
from datetime import UTC, datetime

import pytest

from grounded_faq_api.chat import (
    ChatError,
    ChatService,
    HistoryQueryRewriter,
    OUT_OF_SCOPE_EN,
    OUT_OF_SCOPE_KO,
)
from grounded_faq_api.domain import Message, Source
from grounded_faq_api.providers import DeterministicAnswerGenerator
from grounded_faq_api.providers import ProviderError
from grounded_faq_api.storage import SQLiteConversationStore


class StaticRetriever:
    def __init__(self, sources):
        self.sources = sources
        self.queries = []

    async def search(self, query, limit):
        self.queries.append(query)
        return self.sources[:limit]


def service(tmp_path, sources, answer="Grounded answer"):
    store = SQLiteConversationStore(tmp_path / "db.sqlite", 24)
    token, _ = store.create_session()
    retriever = StaticRetriever(sources)
    generator = DeterministicAnswerGenerator(answer)
    return (
        ChatService(
            store=store,
            retriever=retriever,
            generator=generator,
            rewriter=HistoryQueryRewriter(),
            top_k=3,
            similarity_threshold=0.35,
            rate_limit=20,
        ),
        store,
        token,
        retriever,
        generator,
    )


@pytest.mark.asyncio
async def test_stream_keeps_original_question_and_evidence(tmp_path):
    chat, store, token, retriever, generator = service(
        tmp_path,
        [
            Source(
                id="faq-12345678",
                question="Shipping",
                answer="Three days",
                answer_excerpt="Three days",
                similarity=0.9,
            )
        ],
    )
    events = [event async for event in chat.stream(token, "How long?")]
    assert events[0].event == "sources"
    assert events[-1].event == "completed"
    assert store.messages(token, 10)[0].content == "How long?"
    assert generator.calls[0]["question"] == "How long?"
    assert retriever.queries == ["How long?"]


@pytest.mark.asyncio
async def test_out_of_scope_never_calls_generator_and_localizes(tmp_path):
    chat, store, token, _, generator = service(tmp_path, [])
    events = [event async for event in chat.stream(token, "What is the weather?")]
    assert events[1].data["text"] == OUT_OF_SCOPE_EN
    assert generator.calls == []
    korean_chat, _, korean_token, _, korean_generator = service(tmp_path / "ko", [])
    korean_events = [event async for event in korean_chat.stream(korean_token, "오늘 날씨는요?")]
    assert korean_events[1].data["text"] == OUT_OF_SCOPE_KO
    assert korean_generator.calls == []


@pytest.mark.asyncio
async def test_followup_rewrite_and_nonstreaming_response(tmp_path):
    chat, _, token, retriever, _ = service(
        tmp_path,
        [
            Source(
                id="faq-12345678",
                question="Shipping",
                answer="Three days",
                answer_excerpt="Three days",
                similarity=0.9,
            )
        ],
    )
    await chat.answer(token, "When does delivery arrive?")
    await chat.answer(token, "Then what?")
    assert retriever.queries[-1].startswith("When does delivery arrive?")


@pytest.mark.asyncio
async def test_rewriter_does_not_match_english_cues_inside_words():
    rewriter = HistoryQueryRewriter()
    history = [
        Message(
            id="message-1",
            role="user",
            content="What is the return window?",
            created_at=datetime.now(UTC),
        )
    ]
    assert await rewriter.rewrite("Can I pay with a card or transfer?", history) == (
        "Can I pay with a card or transfer?"
    )


@pytest.mark.asyncio
async def test_one_active_stream_and_reset_cancellation(tmp_path):
    class BlockingGenerator:
        started = asyncio.Event()

        async def stream(self, **kwargs):
            self.started.set()
            await asyncio.Event().wait()
            yield "never"

    store = SQLiteConversationStore(tmp_path / "db.sqlite", 24)
    token, _ = store.create_session()
    generator = BlockingGenerator()
    chat = ChatService(
        store=store,
        retriever=StaticRetriever(
            [
                Source(
                    id="faq-12345678", question="Q", answer="A", answer_excerpt="A", similarity=0.9
                )
            ]
        ),
        generator=generator,
        rewriter=HistoryQueryRewriter(),
        top_k=3,
        similarity_threshold=0.1,
        rate_limit=20,
    )
    stream = chat.stream(token, "Q")
    await anext(stream)
    task = asyncio.create_task(anext(stream))
    await generator.started.wait()
    with pytest.raises(ChatError, match="already streaming"):
        [event async for event in chat.stream(token, "again")]
    chat.cancel(token)
    with pytest.raises(asyncio.CancelledError):
        await task
    await stream.aclose()
    assert store.messages(token, 10)[0].content == "Q"


@pytest.mark.asyncio
async def test_chat_errors_are_typed_and_retryable(tmp_path):
    chat, store, token, _, _ = service(tmp_path, [])
    with pytest.raises(ChatError, match="Start a new conversation") as missing:
        [event async for event in chat.stream("missing-token", "Q")]
    assert missing.value.status_code == 401

    class BrokenRetriever:
        async def search(self, query, limit):
            raise ProviderError("retrieval_failure", "retrieval down")

    broken = ChatService(
        store=store,
        retriever=BrokenRetriever(),
        generator=DeterministicAnswerGenerator(),
        rewriter=HistoryQueryRewriter(),
        top_k=3,
        similarity_threshold=0.1,
        rate_limit=20,
    )
    with pytest.raises(ChatError) as failure:
        [event async for event in broken.stream(token, "Q")]
    assert failure.value.status_code == 502
    assert failure.value.code == "retrieval_failure"


@pytest.mark.asyncio
async def test_generator_timeout_maps_to_504(tmp_path):
    chat, _, token, _, _ = service(
        tmp_path,
        [Source(id="faq-12345678", question="Q", answer="A", answer_excerpt="A", similarity=0.9)],
    )

    class TimeoutGenerator:
        async def stream(self, **kwargs):
            raise TimeoutError
            yield "never"

    chat.generator = TimeoutGenerator()
    with pytest.raises(ChatError) as failure:
        [event async for event in chat.stream(token, "Q")]
    assert failure.value.status_code == 504
