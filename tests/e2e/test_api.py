"""端到端 API 测试"""
from types import SimpleNamespace

import pytest
import pytest_asyncio
import httpx
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.models.db_models import KnowledgeChunk
from main import app


@pytest_asyncio.fixture
async def knowledge_engine():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture
async def knowledge_session(knowledge_engine):
    factory = async_sessionmaker(
        knowledge_engine, class_=AsyncSession, expire_on_commit=False
    )
    async with factory() as session:
        yield session


@pytest_asyncio.fixture
async def knowledge_client(knowledge_session):
    async def override_get_db():
        yield knowledge_session

    app.dependency_overrides[get_db] = override_get_db
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
    app.dependency_overrides.pop(get_db, None)


@pytest_asyncio.fixture
async def seeded_chunks(knowledge_session):
    previous = KnowledgeChunk(
        category="配送政策",
        questions="前一节",
        answer="前一节原文。",
        section_path="配送政策 > 前一节",
        content_type="policy",
        vector_id="private-vector-1",
        vectorize_status="done",
    )
    current = KnowledgeChunk(
        category="配送政策",
        questions="邮费怎么算",
        answer="普通订单运费为 8 元。",
        section_path="配送政策 > 运费说明",
        content_type="policy",
        vector_id="private-vector-2",
        vectorize_status="done",
    )
    next_row = KnowledgeChunk(
        category="配送政策",
        questions="后一节",
        answer="后一节原文。",
        section_path="配送政策 > 后一节",
        content_type="policy",
        vector_id="private-vector-3",
        vectorize_status="done",
    )
    knowledge_session.add_all([previous, current, next_row])
    await knowledge_session.flush()
    current.prev_chunk_id = previous.id
    current.next_chunk_id = next_row.id
    await knowledge_session.commit()
    return SimpleNamespace(previous=previous, current=current, next=next_row)


@pytest.mark.asyncio
async def test_health_check():
    """测试健康检查"""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


@pytest.mark.external
@pytest.mark.asyncio
async def test_stream_chat():
    """测试流式对话"""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/chat/stream",
            json={"session_id": "e2e_test_001", "message": "你好"}
        )
        assert response.status_code == 200
        assert "text/event-stream" in response.headers["content-type"]


@pytest.mark.external
@pytest.mark.asyncio
async def test_context_persistence():
    """测试上下文持久化"""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 第一轮
        await client.post(
            "/api/chat/stream",
            json={"session_id": "e2e_test_002", "message": "我叫李四"}
        )

        # 查询历史
        response = await client.get("/api/chat/history/e2e_test_002")
        assert response.status_code == 200
        messages = response.json()["messages"]
        assert len(messages) >= 2  # 至少有用户消息和助手回复


@pytest.mark.external
@pytest.mark.asyncio
async def test_extraction():
    """测试结构化提取"""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/chat/extract",
            json={"text": "订单999的商品坏了要退款，很急！电话15800000000"}
        )
        assert response.status_code == 200
        data = response.json()
        assert data["order_number"] == "999"
        assert data["issue_type"] == "退款申请"
        assert data["urgency_level"] == "高"
        assert data["sentiment"] == "负面"


@pytest.mark.asyncio
async def test_empty_message_error():
    """测试空消息错误处理"""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/chat/stream",
            json={"session_id": "e2e_test_003", "message": ""}
        )
        assert response.status_code == 400


@pytest.mark.asyncio
async def test_ticket_resume_rejects_invalid_decision(knowledge_client):
    response = await knowledge_client.post(
        "/api/chat/ticket-resume",
        json={"session_id": "missing", "tool_call_id": "tc", "decision": "approve"},
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_chunk_detail_returns_authoritative_context(
    knowledge_client, seeded_chunks
):
    response = await knowledge_client.get(
        f"/api/knowledge/chunks/{seeded_chunks.current.id}"
    )

    assert response.status_code == 200
    body = response.json()
    assert body["current"] == {
        "id": seeded_chunks.current.id,
        "section_path": "配送政策 > 运费说明",
        "content_type": "policy",
        "question": "邮费怎么算",
        "answer": "普通订单运费为 8 元。",
    }
    assert body["previous"]["id"] == seeded_chunks.previous.id
    assert body["next"]["id"] == seeded_chunks.next.id
    assert "vector_id" not in response.text
    assert "vectorize_status" not in response.text


@pytest.mark.asyncio
async def test_chunk_detail_returns_404_for_unknown_id(knowledge_client):
    response = await knowledge_client.get("/api/knowledge/chunks/999999")

    assert response.status_code == 404
    assert response.json() == {"detail": "Knowledge chunk not found"}
