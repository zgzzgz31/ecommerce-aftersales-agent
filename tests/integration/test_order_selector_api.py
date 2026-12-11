from types import SimpleNamespace

import httpx
import pytest

from app.database import get_db
from app.models.db_models import Conversation
from app.models.schemas import OrderOption
from main import app
import app.api.routes as routes


class _Result:
    def __init__(self, conversation):
        self.conversation = conversation

    def scalar_one_or_none(self):
        return self.conversation


class _Db:
    def __init__(self, session_id="known"):
        self.session_id = session_id

    async def execute(self, statement):
        requested_id = next(iter(statement.compile().params.values()), None)
        conversation = Conversation(id=1, session_id=self.session_id) if requested_id == self.session_id else None
        return _Result(conversation)


@pytest.mark.asyncio
async def test_orders_endpoint_returns_stable_public_order_cards(monkeypatch):
    async def fake_db():
        yield _Db()

    class PendingChatService:
        async def has_pending_order_selection(self, _session_id, _db):
            return True

    monkeypatch.setattr(routes, "chat_service", PendingChatService())
    app.dependency_overrides[get_db] = fake_db
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.get("/api/chat/orders", params={"session_id": "known"})
            missing = await client.get("/api/chat/orders", params={"session_id": "missing"})
            accepted = await client.post(
                "/api/chat/order-selection",
                json={"session_id": "known", "order_id": "ORD002"},
            )
    finally:
        app.dependency_overrides.pop(get_db, None)

    assert response.status_code == 200
    assert missing.status_code == 404
    assert accepted.status_code == 200
    assert accepted.json() == {"status": "accepted", "order_id": "ORD002"}
    payload = response.json()
    assert list(payload) == ["items"]
    assert [item["order_id"] for item in payload["items"]] == ["ORD001", "ORD002", "ORD003"]
    assert all(set(item) == set(OrderOption.model_fields) for item in payload["items"])


@pytest.mark.asyncio
async def test_order_selection_rejects_session_without_pending_order(monkeypatch):
    async def fake_db():
        yield _Db()

    class NoPendingChatService:
        async def has_pending_order_selection(self, _session_id, _db):
            return False

    monkeypatch.setattr(routes, "chat_service", NoPendingChatService())
    app.dependency_overrides[get_db] = fake_db
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/api/chat/order-selection",
                json={"session_id": "known", "order_id": "ORD001"},
            )
    finally:
        app.dependency_overrides.pop(get_db, None)

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_order_selection_rejects_extra_fields_unknown_session_and_invalid_order(monkeypatch):
    async def fake_db():
        yield _Db()

    app.dependency_overrides[get_db] = fake_db
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            extra = await client.post(
                "/api/chat/order-selection",
                json={"session_id": "known", "order_id": "ORD001", "extra": True},
            )
            invalid = await client.post(
                "/api/chat/order-selection",
                json={"session_id": "known", "order_id": "ORD999"},
            )
            missing = await client.post(
                "/api/chat/order-selection",
                json={"session_id": "missing", "order_id": "ORD001"},
            )
    finally:
        app.dependency_overrides.pop(get_db, None)

    assert extra.status_code == 422
    assert invalid.status_code == 422
    assert missing.status_code == 404
