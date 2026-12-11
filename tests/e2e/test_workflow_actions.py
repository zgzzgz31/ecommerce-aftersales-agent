"""Explicit workflow action endpoint tests."""

import httpx
import pytest
import pytest_asyncio
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.models.db_models import Conversation, Ticket
from main import app


@pytest_asyncio.fixture
async def action_session():
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:", poolclass=StaticPool
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        session.add(Conversation(session_id="action-session", status="active"))
        await session.commit()
        yield session
    await engine.dispose()


@pytest_asyncio.fixture
async def action_client(action_session):
    async def override_get_db():
        yield action_session

    app.dependency_overrides[get_db] = override_get_db
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
    app.dependency_overrides.pop(get_db, None)


async def ticket_count(session: AsyncSession) -> int:
    result = await session.execute(select(func.count(Ticket.id)))
    return int(result.scalar_one())


@pytest.mark.asyncio
async def test_explicit_create_ticket_action_writes_exactly_one_ticket(
    action_client, action_session
):
    response = await action_client.post(
        "/api/chat/actions/create-ticket",
        json={
            "session_id": "action-session",
            "description": "商品收到后损坏，申请处理",
            "ticket_type": "complaint",
        },
    )

    assert response.status_code == 200
    assert set(response.json()) == {"status", "ticket_no"}
    assert response.json()["status"] == "created"
    assert response.json()["ticket_no"].startswith("TK")
    assert await ticket_count(action_session) == 1


@pytest.mark.asyncio
async def test_blank_description_is_rejected_without_writing_ticket(
    action_client, action_session
):
    response = await action_client.post(
        "/api/chat/actions/create-ticket",
        json={
            "session_id": "action-session",
            "description": "   ",
            "ticket_type": "complaint",
        },
    )

    assert response.status_code in {400, 422}
    assert await ticket_count(action_session) == 0


@pytest.mark.asyncio
async def test_invalid_type_and_missing_session_are_rejected_without_writes(
    action_client, action_session
):
    invalid_type = await action_client.post(
        "/api/chat/actions/create-ticket",
        json={
            "session_id": "action-session",
            "description": "需要人工处理",
            "ticket_type": "unsupported",
        },
    )
    missing_session = await action_client.post(
        "/api/chat/actions/create-ticket",
        json={
            "session_id": "unknown-session",
            "description": "需要人工处理",
            "ticket_type": "other",
        },
    )

    assert invalid_type.status_code == 422
    assert missing_session.status_code == 404
    assert await ticket_count(action_session) == 0


@pytest.mark.asyncio
async def test_no_click_and_handoff_do_not_write_or_expose_backend_action(
    action_client, action_session
):
    assert await ticket_count(action_session) == 0
    handoff = await action_client.post(
        "/api/chat/actions/handoff",
        json={"session_id": "action-session"},
    )

    assert handoff.status_code == 404
    assert await ticket_count(action_session) == 0
