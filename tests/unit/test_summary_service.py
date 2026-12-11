"""Focused contracts for non-blocking append-only conversation summaries."""

from dataclasses import dataclass

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models.db_models import Conversation
from app.prompts.conversation_summary_prompt import build_conversation_summary_prompt
from app.repositories.conversation_summary_repo import ConversationSummaryRepository
from app.services.context_types import ContextMessage
from app.services.summary_service import SummaryService


@dataclass
class FakeResponse:
    content: str


class FakeModel:
    def __init__(self, content: str = "订单 ORD001：用户咨询退款，问题尚未解决。", delay: float = 0):
        self.content = content
        self.delay = delay
        self.calls = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        if self.delay:
            import asyncio

            await asyncio.sleep(self.delay)
        return FakeResponse(self.content)


def _messages(count: int = 3):
    return [
        ContextMessage(id=index, role="user" if index % 2 else "assistant", content=("订单 ORD001 退款 " * 12))
        for index in range(1, count + 1)
    ]


@pytest_asyncio.fixture
async def session_factory():
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        session.add(Conversation(id=1, session_id="summary-test"))
        await session.commit()
    yield factory
    await engine.dispose()


def test_summary_prompt_contract_is_explicit_and_read_only():
    prompt = build_conversation_summary_prompt(
        _messages(2), existing_summaries=["早期摘要，不是本批次事实"]
    )
    assert "只根据" in prompt
    assert "订单号" in prompt
    assert "禁止" in prompt and "补写" in prompt
    assert "寒暄" in prompt
    assert "50 到 200" in prompt
    assert "existing_summaries_read_only" in prompt
    assert "早期摘要，不是本批次事实" in prompt


@pytest.mark.asyncio
async def test_below_threshold_skips_and_threshold_schedules(session_factory):
    model = FakeModel()
    service = SummaryService(
        model=model,
        session_factory=session_factory,
        layer2_budget=100,
        trigger_ratio=0.8,
    )
    assert service.schedule(1, messages=[ContextMessage(1, "user", "short")], from_msg_id=1, upto_msg_id=1) is False
    assert service.schedule(1, messages=_messages(), from_msg_id=1, upto_msg_id=3) is True
    await service.wait_for_tasks()
    assert len(model.calls) == 1


@pytest.mark.asyncio
async def test_success_appends_segment_and_advances_projection(session_factory):
    model = FakeModel()
    service = SummaryService(
        model=model,
        session_factory=session_factory,
        layer2_budget=1,
        trigger_ratio=0,
    )
    assert service.schedule(1, messages=_messages(), from_msg_id=1, upto_msg_id=3)
    await service.wait_for_tasks()
    async with session_factory() as session:
        conversation = await session.get(Conversation, 1)
        assert conversation.summary_upto_msg_id == 3
        assert conversation.layer1_from_msg_id == 3
        assert "ORD001" in conversation.summary
        assert len(await ConversationSummaryRepository(session).list_for_conversation(1)) == 1


@pytest.mark.asyncio
async def test_empty_result_keeps_boundaries_and_next_schedule_can_retry(session_factory):
    model = FakeModel(content="   ")
    service = SummaryService(
        model=model,
        session_factory=session_factory,
        layer2_budget=1,
        trigger_ratio=0,
    )
    assert service.schedule(1, messages=_messages(), from_msg_id=1, upto_msg_id=3)
    await service.wait_for_tasks()
    async with session_factory() as session:
        conversation = await session.get(Conversation, 1)
        assert conversation.summary_upto_msg_id is None
        assert conversation.layer1_from_msg_id is None


@pytest.mark.asyncio
async def test_only_one_task_runs_per_conversation(session_factory):
    model = FakeModel(delay=0.02)
    service = SummaryService(
        model=model,
        session_factory=session_factory,
        layer2_budget=1,
        trigger_ratio=0,
    )
    first = service.schedule(1, messages=_messages(), from_msg_id=1, upto_msg_id=3)
    second = service.schedule(1, messages=_messages(), from_msg_id=1, upto_msg_id=3)
    assert first is True
    assert second is False
    await service.wait_for_tasks()
    assert len(model.calls) == 1
