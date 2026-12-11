"""Visitor-scoped conversation API contracts for ch07."""

import pytest
import pytest_asyncio
from fastapi import HTTPException
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.api.routes import get_conversation_messages, get_history, list_conversations
from app.database import Base
from app.models.db_models import Conversation
from app.repositories.message_repo import MessageRepository


@pytest_asyncio.fixture
async def db():
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        yield session
    await engine.dispose()


@pytest.mark.asyncio
async def test_list_and_reload_are_visitor_scoped_and_filter_tools(db):
    first = Conversation(session_id="api-first", user_id="visitor-a")
    second = Conversation(session_id="api-second", user_id="visitor-a")
    hidden = Conversation(session_id="api-hidden", user_id="visitor-b")
    db.add_all([first, second, hidden])
    await db.flush()
    messages = MessageRepository(db)
    await messages.add_message(first.id, "user", "首个问题")
    await messages.add_message(first.id, "tool", "内部结果")
    await messages.add_message(first.id, "assistant", "首个回答")
    await messages.add_message(second.id, "user", "第二个问题")
    await db.commit()

    listing = await list_conversations("visitor-a", db)
    assert [item.session_id for item in listing.items] == ["api-second", "api-first"]
    assert listing.items[-1].preview == "首个问题"

    loaded = await get_conversation_messages(first.id, "visitor-a", db)
    assert [(item.role, item.content) for item in loaded.messages] == [
        ("user", "首个问题"),
        ("assistant", "首个回答"),
    ]


@pytest.mark.asyncio
async def test_legacy_history_reads_database_rows(db):
    conversation = Conversation(session_id="api-history", user_id="visitor-a")
    db.add(conversation)
    await db.flush()
    repo = MessageRepository(db)
    await repo.add_message(conversation.id, "user", "问题")
    await repo.add_message(conversation.id, "assistant", "回答")
    await repo.add_message(conversation.id, "tool", "不暴露")
    await db.commit()

    payload = await get_history("api-history", db)
    assert payload["messages"] == [
        {"role": "user", "content": "问题"},
        {"role": "assistant", "content": "回答"},
    ]


@pytest.mark.asyncio
async def test_conversation_api_rejects_blank_unknown_and_wrong_owner(db):
    row = Conversation(session_id="api-owner", user_id="visitor-a")
    db.add(row)
    await db.flush()

    with pytest.raises(HTTPException) as blank:
        await list_conversations("   ", db)
    assert blank.value.status_code == 422

    with pytest.raises(HTTPException) as unknown:
        await get_conversation_messages(999999, "visitor-a", db)
    assert unknown.value.status_code == 404

    with pytest.raises(HTTPException) as wrong_owner:
        await get_conversation_messages(row.id, "visitor-b", db)
    assert wrong_owner.value.status_code == 403
