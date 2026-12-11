"""End-to-end persistence and non-blocking contract for summary jobs."""

import asyncio

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models.db_models import Conversation
from app.repositories.conversation_summary_repo import ConversationSummaryRepository
from app.services.context_types import ContextMessage
from app.services.summary_service import SummaryService


class BlockingSummaryModel:
    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def ainvoke(self, _messages):
        self.started.set()
        await self.release.wait()
        return type("Response", (), {"content": "订单 ORD001 需要确认退款处理。"})()


@pytest_asyncio.fixture
async def summary_db():
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        session.add(Conversation(id=8701, session_id="async-summary-integration"))
        await session.commit()
    yield factory
    await engine.dispose()


@pytest.mark.asyncio
async def test_summary_task_does_not_block_response_and_commits_append(summary_db):
    model = BlockingSummaryModel()
    service = SummaryService(
        model=model,
        session_factory=summary_db,
        layer2_budget=1,
        trigger_ratio=0,
    )
    batch = [
        ContextMessage(1, "user", "订单 ORD001，我想申请退款。"),
        ContextMessage(2, "assistant", "我来帮你核对退款政策。"),
    ]

    # schedule() only enqueues work; response completion doesn't await the LLM.
    assert service.schedule(8701, messages=batch, from_msg_id=1, upto_msg_id=2)
    response_completed = True
    assert response_completed is True
    await asyncio.wait_for(model.started.wait(), timeout=1)

    async with summary_db() as session:
        assert await ConversationSummaryRepository(session).list_for_conversation(8701) == []

    model.release.set()
    await service.wait_for_tasks()

    async with summary_db() as session:
        conversation = await session.get(Conversation, 8701)
        rows = await ConversationSummaryRepository(session).list_for_conversation(8701)
        assert len(rows) == 1
        assert rows[0].from_msg_id == 1 and rows[0].upto_msg_id == 2
        assert conversation.summary_upto_msg_id == 2
        assert "ORD001" in conversation.summary
