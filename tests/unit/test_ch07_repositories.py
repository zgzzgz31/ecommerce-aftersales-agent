"""Focused persistence contracts for ch07 conversation context management."""

import pytest
import pytest_asyncio
from sqlalchemy import inspect, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models.db_models import Conversation, ConversationSummary, Message
from app.repositories.conversation_repo import ConversationRepository
from app.repositories.conversation_summary_repo import ConversationSummaryRepository
from app.repositories.message_repo import MessageRepository


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as db:
        yield db
        await db.rollback()
    await engine.dispose()


async def _conversation(session: AsyncSession, *, visitor: str | None = None, suffix: str = ""):
    row = Conversation(session_id=f"ch07-{suffix or id(session)}", user_id=visitor)
    session.add(row)
    await session.flush()
    return row


@pytest.mark.asyncio
async def test_conversation_schema_has_context_boundaries(session):
    columns = {column.name for column in Conversation.__table__.columns}
    assert {"summary", "summary_upto_msg_id", "layer1_from_msg_id"} <= columns
    assert {"conversation_id", "seq", "from_msg_id", "upto_msg_id", "content"} <= {
        column.name for column in ConversationSummary.__table__.columns
    }
    assert any(
        constraint.name == "uk_conv_seq"
        for constraint in ConversationSummary.__table__.constraints
    )


@pytest.mark.asyncio
async def test_list_for_visitor_is_newest_first_and_excludes_unbound(session):
    first = await _conversation(session, visitor="visitor-1", suffix="first")
    second = await _conversation(session, visitor="visitor-1", suffix="second")
    await _conversation(session, visitor=None, suffix="unbound")
    first.updated_at = first.updated_at.replace(year=2020)
    second.updated_at = second.updated_at.replace(year=2025)
    await session.flush()

    rows = await ConversationRepository(session).list_for_visitor("visitor-1")
    assert [row.id for row in rows] == [second.id, first.id]
    with pytest.raises(ValueError):
        await ConversationRepository(session).list_for_visitor("  ")


@pytest.mark.asyncio
async def test_bind_visitor_is_first_writer_wins(session):
    row = await _conversation(session, suffix="bind")
    repo = ConversationRepository(session)
    bound = await repo.bind_visitor(row.id, "visitor-a")
    assert bound.user_id == "visitor-a"
    assert (await repo.bind_visitor(row.id, "visitor-a")).user_id == "visitor-a"
    with pytest.raises(PermissionError):
        await repo.bind_visitor(row.id, "visitor-b")
    with pytest.raises(ValueError):
        await repo.bind_visitor(row.id, "")


@pytest.mark.asyncio
async def test_context_boundary_update_requires_existing_conversation(session):
    row = await _conversation(session, suffix="boundaries")
    repo = ConversationRepository(session)
    await repo.update_context_boundaries(
        row.id, summary="facts", summary_upto_msg_id=12, layer1_from_msg_id=20
    )
    await session.refresh(row)
    assert (row.summary, row.summary_upto_msg_id, row.layer1_from_msg_id) == ("facts", 12, 20)
    with pytest.raises(ValueError):
        await repo.update_context_boundaries(
            999999, summary=None, summary_upto_msg_id=None, layer1_from_msg_id=None
        )


@pytest.mark.asyncio
async def test_all_messages_are_ordered_by_id_and_include_tool_rows(session):
    row = await _conversation(session, suffix="messages")
    repo = MessageRepository(session)
    await repo.add_message(row.id, "assistant", "a")
    await repo.add_message(row.id, "user", "u")
    await repo.add_message(row.id, "tool", "tool-result", tool_name="query_order")
    messages = await repo.get_all_messages_by_conversation(row.id)
    assert [message.role for message in messages] == ["assistant", "user", "tool"]
    assert [message.id for message in messages] == sorted(message.id for message in messages)


@pytest.mark.asyncio
async def test_summary_append_is_idempotent_per_conversation_and_upto(session):
    row = await _conversation(session, suffix="summary")
    repo = ConversationSummaryRepository(session)
    first = await repo.append(row.id, 1, 5, "first facts")
    duplicate = await repo.append(row.id, 1, 5, "different text")
    second = await repo.append(row.id, 6, 10, "second facts")
    assert duplicate.id == first.id
    assert duplicate.content == "first facts"
    assert second.seq == 2
    assert [item.seq for item in await repo.list_for_conversation(row.id)] == [1, 2]
    with pytest.raises(ValueError):
        await repo.append(row.id, 11, 10, "invalid")
    with pytest.raises(ValueError):
        await repo.append(999999, 1, 2, "missing conversation")
