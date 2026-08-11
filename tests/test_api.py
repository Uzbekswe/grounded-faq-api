from fastapi.testclient import TestClient

from grounded_faq_api.config import Settings
from grounded_faq_api.domain import Source, StreamEvent
from grounded_faq_api.main import _build_service, _missing, create_app
from grounded_faq_api.storage import SQLiteConversationStore


def settings(tmp_path, **overrides):
    return Settings(database_url=f"sqlite:///{tmp_path / 'db.sqlite'}", **overrides)


class FakeService:
    def __init__(self):
        self.deleted = []

    async def stream(self, token, question):
        yield StreamEvent(
            event="sources",
            data={
                "sources": [
                    Source(
                        id="faq-12345678", question="Q", answer_excerpt="A", similarity=0.9
                    ).model_dump()
                ]
            },
        )
        yield StreamEvent(event="delta", data={"text": "Answer"})
        yield StreamEvent(
            event="completed", data={"message_id": "message-1", "out_of_scope": False}
        )

    async def answer(self, token, question):
        from grounded_faq_api.domain import ChatResponse

        return ChatResponse(message_id="message-1", answer="Answer", sources=[], out_of_scope=False)

    def cancel(self, token):
        self.deleted.append(token)


def test_docs_sessions_json_and_sse(tmp_path):
    app = create_app(settings(tmp_path), service=FakeService())
    with TestClient(app) as client:
        assert client.get("/", follow_redirects=False).status_code == 307
        assert client.get("/openapi.json").status_code == 200
        assert client.post("/api/v1/sessions").status_code == 201
        json_response = client.post("/api/v1/chat", json={"message": "Q"})
        assert json_response.status_code == 200
        assert json_response.json()["answer"] == "Answer"
        streamed = client.post("/api/v1/chat/stream", json={"message": "Q"})
        assert "event: sources" in streamed.text
        assert "event: completed" in streamed.text
        assert client.get("/api/v1/sessions/current/messages").json()["items"] == []
        assert client.delete("/api/v1/sessions/current").status_code == 204


def test_unconfigured_openai_is_safe(tmp_path):
    app = create_app(settings(tmp_path, ai_provider="openai"))
    with TestClient(app) as client:
        assert client.get("/api/v1/config").json()["missing"] == ["OPENAI_API_KEY", "FAQ_INDEX"]
        client.post("/api/v1/sessions")
        assert client.post("/api/v1/chat", json={"message": "Q"}).status_code == 503


def test_validation_and_missing_session_errors(tmp_path):
    app = create_app(settings(tmp_path), service=FakeService())
    with TestClient(app) as client:
        assert client.post("/api/v1/chat", json={"message": ""}).status_code == 422
        assert client.post("/api/v1/chat", json={"message": "Q"}).status_code == 401


def test_ready_config_reset_and_capacity(tmp_path):
    service = FakeService()
    app = create_app(settings(tmp_path, max_active_sessions=1), service=service)
    with TestClient(app) as client:
        assert client.get("/health/live").json() == {"status": "ok"}
        assert client.get("/health/ready").json() == {"ready": True, "missing": []}
        assert client.get("/api/v1/config").json()["provider"] == "ollama"
        client.post("/api/v1/sessions")
        assert client.post("/api/v1/sessions").status_code == 429
        assert client.delete("/api/v1/sessions/current").status_code == 204
    assert service.deleted


def test_sse_serializes_safe_chat_errors(tmp_path):
    class ErrorService:
        async def stream(self, token, question):
            from grounded_faq_api.chat import ChatError

            raise ChatError("provider_timeout", "safe timeout", 504, True)
            yield  # pragma: no cover

    app = create_app(settings(tmp_path), service=ErrorService())
    with TestClient(app) as client:
        client.post("/api/v1/sessions")
        response = client.post("/api/v1/chat/stream", json={"message": "Q"})
    assert "provider_timeout" in response.text
    assert "safe timeout" in response.text


def test_history_expiry_and_json_error_mapping(tmp_path):
    class ErrorAnswerService(FakeService):
        async def answer(self, token, question):
            from grounded_faq_api.chat import ChatError

            raise ChatError("provider_failure", "safe failure", 502, True)

    app = create_app(settings(tmp_path), service=ErrorAnswerService())
    with TestClient(app) as client:
        client.post("/api/v1/sessions")
        token = client.cookies.get("grounded_faq_session")
        app.state.store.delete_session(token)
        assert client.get("/api/v1/sessions/current/messages").status_code == 401
        client.post("/api/v1/sessions")
        response = client.post("/api/v1/chat", json={"message": "Q"})
        assert response.status_code == 502
        assert response.json()["detail"]["code"] == "provider_failure"


def test_service_builder_and_missing_probe(tmp_path):
    ollama_settings = settings(
        tmp_path, ai_provider="ollama", chroma_path=tmp_path / "missing-index"
    )
    store = SQLiteConversationStore(ollama_settings.database_path, 24)
    assert _build_service(ollama_settings, store).__class__.__name__ == "ChatService"
    openai_settings = settings(tmp_path / "openai", ai_provider="openai", openai_api_key="key")
    openai_store = SQLiteConversationStore(openai_settings.database_path, 24)
    assert _build_service(openai_settings, openai_store).__class__.__name__ == "ChatService"

    async def probe(settings):
        return ["CHAT_MODEL"]

    import asyncio

    assert asyncio.run(_missing(ollama_settings, store, probe)) == ["CHAT_MODEL", "FAQ_INDEX"]
