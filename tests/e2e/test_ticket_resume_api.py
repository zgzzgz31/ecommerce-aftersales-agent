import json

import httpx
import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

import app.api.routes as routes
from app.database import Base, get_db
from app.models.db_models import Conversation
from main import app


@pytest_asyncio.fixture
async def api_session():
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:", poolclass=StaticPool
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        session.add(Conversation(session_id="ticket-api"))
        await session.commit()
        yield session
    await engine.dispose()


@pytest_asyncio.fixture
async def api_client(api_session):
    async def override_get_db():
        yield api_session

    app.dependency_overrides[get_db] = override_get_db
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
    app.dependency_overrides.pop(get_db, None)


def _sse_payloads(body: str):
    return [
        json.loads(line.removeprefix("data: "))
        for line in body.splitlines()
        if line.startswith("data: ")
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["confirm", "cancel"])
async def test_ticket_resume_streams_confirm_and_cancel(api_client, monkeypatch, decision):
    calls = []

    class FakeChatService:
        async def resume_ticket(self, session_id, selected_decision, tool_call_id, db):
            calls.append((session_id, selected_decision, tool_call_id))
            yield {"type": "tool_result", "tool": "create_ticket", "result": selected_decision}
            yield {"type": "done"}

    monkeypatch.setattr(routes, "chat_service", FakeChatService())
    response = await api_client.post(
        "/api/chat/ticket-resume",
        json={
            "session_id": "ticket-api",
            "tool_call_id": "tc-api",
            "decision": decision,
        },
    )

    assert response.status_code == 200
    assert "text/event-stream" in response.headers["content-type"]
    assert _sse_payloads(response.text)[-1] == {"type": "done"}
    assert calls == [("ticket-api", decision, "tc-api")]


@pytest.mark.asyncio
async def test_ticket_resume_rejects_pending_call_mismatch(api_client, monkeypatch):
    class FakeChatService:
        async def resume_ticket(self, session_id, decision, tool_call_id, db):
            yield {
                "type": "error",
                "error": "InvalidToolCall",
                "message": "ticket confirmation does not match the pending call",
            }

    monkeypatch.setattr(routes, "chat_service", FakeChatService())
    response = await api_client.post(
        "/api/chat/ticket-resume",
        json={
            "session_id": "ticket-api",
            "tool_call_id": "wrong",
            "decision": "confirm",
        },
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_stream_ticket_preview_exposes_public_fields_only(api_client, monkeypatch):
    class FakeChatService:
        async def stream_chat(self, session_id, message, db, **kwargs):
            yield {
                "type": "ticket_preview",
                "conversation_id": 42,
                "tool_call_id": "tc-preview",
                "ticket_type": "complaint",
                "description": "broken",
                "args": {"secret": "must not leak"},
            }
            yield {"type": "done"}

    monkeypatch.setattr(routes, "chat_service", FakeChatService())
    response = await api_client.post(
        "/api/chat/stream",
        json={"session_id": "ticket-api", "message": "create a ticket"},
    )

    assert response.status_code == 200
    payloads = _sse_payloads(response.text)
    preview = next(item for item in payloads if item["type"] == "ticket_preview")
    assert preview == {
        "type": "ticket_preview",
        "conversation_id": 42,
        "tool_call_id": "tc-preview",
        "ticket_type": "complaint",
        "description": "broken",
    }
    assert "secret" not in response.text


@pytest.mark.asyncio
async def test_ticket_resume_validates_decision_and_session(api_client, monkeypatch):
    class FakeChatService:
        async def resume_ticket(self, *args):
            raise AssertionError("service must not be called for invalid input")

    monkeypatch.setattr(routes, "chat_service", FakeChatService())
    invalid_decision = await api_client.post(
        "/api/chat/ticket-resume",
        json={"session_id": "ticket-api", "tool_call_id": "tc", "decision": "approve"},
    )
    missing_session = await api_client.post(
        "/api/chat/ticket-resume",
        json={"session_id": "unknown", "tool_call_id": "tc", "decision": "confirm"},
    )
    assert invalid_decision.status_code == 422
    assert missing_session.status_code == 422


@pytest.mark.asyncio
async def test_stream_error_uses_public_error_shape(api_client, monkeypatch):
    class FakeChatService:
        async def stream_chat(self, session_id, message, db, **kwargs):
            raise RuntimeError("upstream unavailable")
            yield  # pragma: no cover

    monkeypatch.setattr(routes, "chat_service", FakeChatService())
    response = await api_client.post(
        "/api/chat/stream",
        json={"session_id": "ticket-api", "message": "hello"},
    )

    assert response.status_code == 200
    assert _sse_payloads(response.text)[-1] == {
        "type": "error",
        "error": "InternalError",
        "message": "Internal server error",
    }


@pytest.mark.asyncio
async def test_ticket_resume_initialization_error_is_sse(api_client, monkeypatch):
    class BrokenStream:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise RuntimeError("checkpoint unavailable")

    class FakeChatService:
        def resume_ticket(self, *args):
            return BrokenStream()

    monkeypatch.setattr(routes, "chat_service", FakeChatService())
    response = await api_client.post(
        "/api/chat/ticket-resume",
        json={
            "session_id": "ticket-api",
            "tool_call_id": "tc-api",
            "decision": "confirm",
        },
    )

    assert response.status_code == 200
    assert _sse_payloads(response.text) == [{
        "type": "error",
        "error": "InternalError",
        "message": "Internal server error",
    }]
