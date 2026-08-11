"""FastAPI HTTP boundary for the grounded FAQ service."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Cookie, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse

from .chat import ChatError, ChatService, HistoryQueryRewriter
from .config import Settings, get_settings
from .domain import ChatRequest, StreamEvent
from .providers import (
    ChromaRetriever,
    OllamaProvider,
    OpenAIAnswerProvider,
    OpenAIEmbeddingProvider,
    index_is_ready,
    provider_missing,
)
from .storage import SQLiteConversationStore, SessionCapacityError

COOKIE_NAME = "grounded_faq_session"
ProviderProbe = Callable[[Settings], Awaitable[list[str]]]


class UnconfiguredService:
    async def stream(self, token: str, question: str) -> AsyncIterator[StreamEvent]:
        raise ChatError("not_configured", "The chatbot is not configured yet.", 503)
        yield  # pragma: no cover


def _sse(event: StreamEvent) -> str:
    return f"event: {event.event}\ndata: {json.dumps(event.data, ensure_ascii=False)}\n\n"


async def _event_stream(
    service: ChatService | UnconfiguredService, token: str, question: str
) -> AsyncIterator[str]:
    try:
        async for event in service.stream(token, question):
            yield _sse(event)
    except asyncio.CancelledError:
        raise
    except ChatError as error:
        yield _sse(
            StreamEvent(
                event="error",
                data={"code": error.code, "message": error.message, "retryable": error.retryable},
            )
        )


def _build_service(
    settings: Settings, store: SQLiteConversationStore
) -> ChatService | UnconfiguredService:
    if not settings.is_provider_configured:
        return UnconfiguredService()
    if settings.ai_provider == "ollama":
        provider = OllamaProvider(
            settings.ollama_base_url,
            settings.provider_timeout_seconds,
            settings.resolved_chat_model,
            settings.resolved_embedding_model,
        )
        generator: Any = provider
        embedder: Any = provider
    else:
        generator = OpenAIAnswerProvider(
            settings.provider_api_key,
            settings.resolved_chat_model,
            settings.provider_timeout_seconds,
            settings.max_output_tokens,
        )
        embedder = OpenAIEmbeddingProvider(
            settings.provider_api_key,
            settings.resolved_embedding_model,
            settings.provider_timeout_seconds,
        )
    return ChatService(
        store=store,
        retriever=ChromaRetriever(
            path=settings.chroma_path,
            embedder=embedder,
            provider=settings.ai_provider,
            embedding_model=settings.resolved_embedding_model,
        ),
        generator=generator,
        rewriter=HistoryQueryRewriter(),
        top_k=settings.top_k,
        similarity_threshold=settings.similarity_threshold,
        rate_limit=settings.session_rate_limit,
        history_message_limit=settings.history_message_limit,
        evidence_excerpt_chars=settings.evidence_excerpt_chars,
    )


async def _missing(
    settings: Settings, store: SQLiteConversationStore, probe: ProviderProbe
) -> list[str]:
    missing = [*settings.missing_configuration]
    if not store.health_check():
        missing.append("DATABASE")
    if not missing:
        missing.extend(await probe(settings))
    if not index_is_ready(
        settings.chroma_path, settings.resolved_embedding_model, settings.ai_provider
    ):
        missing.append("FAQ_INDEX")
    return list(dict.fromkeys(missing))


def create_app(
    settings: Settings | None = None,
    service: ChatService | UnconfiguredService | None = None,
    provider_probe: ProviderProbe | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    store = SQLiteConversationStore(
        settings.database_path,
        settings.session_ttl_hours,
        max_active_sessions=settings.max_active_sessions,
        max_messages_per_session=settings.max_messages_per_session,
    )
    active_service = service or _build_service(settings, store)
    probe = provider_probe or provider_missing

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.store = store
        app.state.service = active_service
        yield

    app = FastAPI(title="Grounded FAQ API", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.store = store
    app.state.service = active_service
    app.state.service_injected = service is not None
    app.state.provider_probe = probe

    async def missing_for(request: Request) -> list[str]:
        if request.app.state.service_injected:
            return []
        return await _missing(
            request.app.state.settings, request.app.state.store, request.app.state.provider_probe
        )

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/docs", status_code=307)

    @app.get("/health/live")
    async def live() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready")
    async def ready(request: Request) -> JSONResponse:
        missing = await missing_for(request)
        return JSONResponse(
            status_code=200 if not missing else 503,
            content={"ready": not missing, "missing": missing},
        )

    @app.get("/api/v1/config")
    async def config(request: Request) -> dict[str, object]:
        current: Settings = request.app.state.settings
        missing = await missing_for(request)
        return {
            "ready": not missing,
            "provider": current.ai_provider,
            "chat_model": current.resolved_chat_model,
            "embedding_model": current.resolved_embedding_model,
            "missing": missing,
        }

    @app.post("/api/v1/sessions", status_code=201)
    async def create_session(request: Request, response: Response) -> dict[str, object]:
        try:
            token, session = request.app.state.store.create_session()
        except SessionCapacityError as error:
            raise HTTPException(
                status_code=429, detail="Session capacity is temporarily full."
            ) from error
        response.set_cookie(
            COOKIE_NAME,
            token,
            httponly=True,
            samesite="lax",
            secure=settings.cookie_secure,
            max_age=settings.session_ttl_hours * 3600,
            path="/",
        )
        return {"id": session.id, "expires_at": session.expires_at.isoformat()}

    def require_token(token: str | None) -> str:
        if not token:
            raise HTTPException(status_code=401, detail="Start a new conversation first.")
        return token

    @app.get("/api/v1/sessions/current/messages")
    async def messages(
        request: Request,
        limit: int | None = None,
        cursor: str | None = None,
        grounded_faq_session: str | None = Cookie(default=None, alias=COOKIE_NAME),
    ) -> dict[str, object]:
        token = require_token(grounded_faq_session)
        if request.app.state.store.get_session(token) is None:
            raise HTTPException(status_code=401, detail="Session expired. Start again.")
        page = request.app.state.store.history_page(
            token, limit or settings.history_page_size, cursor
        )
        return page.model_dump(mode="json")

    @app.delete("/api/v1/sessions/current", status_code=204)
    async def delete_session(
        request: Request,
        response: Response,
        grounded_faq_session: str | None = Cookie(default=None, alias=COOKIE_NAME),
    ) -> Response:
        token = require_token(grounded_faq_session)
        if hasattr(request.app.state.service, "cancel"):
            request.app.state.service.cancel(token)
        request.app.state.store.delete_session(token)
        response.delete_cookie(COOKIE_NAME, path="/")
        return Response(status_code=204)

    @app.post("/api/v1/chat")
    async def chat(
        request: Request,
        body: ChatRequest,
        grounded_faq_session: str | None = Cookie(default=None, alias=COOKIE_NAME),
    ) -> object:
        token = require_token(grounded_faq_session)
        missing = await missing_for(request)
        if missing:
            raise HTTPException(status_code=503, detail="The chatbot is not configured yet.")
        try:
            return await request.app.state.service.answer(token, body.message)
        except ChatError as error:
            raise HTTPException(
                status_code=error.status_code,
                detail={"code": error.code, "message": error.message, "retryable": error.retryable},
            ) from error

    @app.post("/api/v1/chat/stream")
    async def chat_stream(
        request: Request,
        body: ChatRequest,
        grounded_faq_session: str | None = Cookie(default=None, alias=COOKIE_NAME),
    ) -> StreamingResponse:
        token = require_token(grounded_faq_session)
        missing = await missing_for(request)
        if missing:
            raise HTTPException(status_code=503, detail="The chatbot is not configured yet.")
        return StreamingResponse(
            _event_stream(request.app.state.service, token, body.message),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


app = create_app()


def run() -> None:  # pragma: no cover - exercised by the process launcher
    import uvicorn

    uvicorn.run("grounded_faq_api.main:app", host="0.0.0.0", port=8000, reload=False)
