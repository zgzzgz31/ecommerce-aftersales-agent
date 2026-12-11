import httpx
import pytest

from app.database import get_db
from main import app
import app.api.routes as routes


@pytest.mark.asyncio
async def test_chat_stream_flushes_initial_status_and_disables_proxy_buffering(monkeypatch):
    class FakeChatService:
        async def stream_chat(self, _session_id, _message, _db):
            yield {"type": "chunk", "content": "已收到"}
            yield {"type": "order_options", "items": [{"order_id": "ORD001"}]}
            yield {"type": "done", "assistant_message_id": 117}

    async def fake_db():
        yield object()

    monkeypatch.setattr(routes, "chat_service", FakeChatService())
    app.dependency_overrides[get_db] = fake_db
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/api/chat/stream",
                json={"session_id": "stream-test", "message": "你好"},
            )
    finally:
        app.dependency_overrides.pop(get_db, None)

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-cache, no-transform"
    assert response.headers["x-accel-buffering"] == "no"
    assert '"type": "status"' in response.text
    assert '"type": "chunk"' in response.text
    assert '"type": "order_options"' in response.text
    assert '"assistant_message_id": 117' in response.text
