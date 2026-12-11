"""Deterministic acceptance coverage for ch07 conversation context management."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
import pytest_asyncio
from langchain_core.messages import SystemMessage
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models.db_models import Conversation
from app.repositories.conversation_repo import ConversationRepository
from app.services.context_manager import ContextManager
from app.services.context_types import ContextBoundaries, ContextLimits, ContextMessage
from app.services.summary_service import SummaryService
from app.services.token_budget import ContextBudgetCalculator


SAMPLES_PATH = Path(__file__).parents[1] / "evals" / "ch07_context_samples.jsonl"


def _samples() -> list[dict]:
    return [
        json.loads(line)
        for line in SAMPLES_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _sample(sample_id: str) -> dict:
    return next(item for item in _samples() if item["id"] == sample_id)


def test_ch07_fixture_covers_default_cascade_and_two_visitors():
    samples = _samples()
    assert {sample["kind"] for sample in samples} == {
        "default_window",
        "budget_cascade",
        "visitor_isolation",
    }
    assert sum(sample["kind"] == "visitor_isolation" for sample in samples) == 2


def test_default_window_twenty_turns_stays_uncompressed():
    sample = _sample("default_window_twenty_turns")
    budget = ContextBudgetCalculator(
        model_context_window=18000,
        max_output_tokens=2000,
        context_safety_margin=300,
        summary_layer1_ratio=0.7,
    ).calculate(
        system_tokens=2500,
        current_user_tokens=2000,
        evidence_tokens=3000,
        summary_tokens=1000,
        react_peak_tokens=1550,
    )
    assert (budget.history_tokens, budget.layer1_tokens, budget.layer2_tokens) == (5650, 3954, 1695)

    messages = [
        ContextMessage(index, role, f"turn {index} {role}", turn_index=(index + 1) // 2)
        for index in range(1, sample["turns"] * 2 + 1)
        for role in (["user"] if index % 2 else ["assistant"])
    ]
    projection = ContextManager().build_projection(
        system_message=SystemMessage(content="stable system"),
        messages=messages,
        summaries=[],
        current_user="当前问题",
        evidence_text="",
        boundaries=ContextBoundaries(),
        limits=ContextLimits(
            history_tokens=budget.history_tokens,
            layer1_tokens=budget.history_tokens,
            layer2_tokens=0,
        ),
    )
    assert projection.summary_upto_msg_id is None
    assert projection.history_tokens < budget.history_tokens
    assert len(projection.history_ctx) == sample["turns"] * 2
    assert sample["expected"]["summary_segments"] == 0


def test_demo_budget_projection_keeps_summary_before_evidence_and_order_followup():
    sample = _sample("demo_budget_cascade")
    budget = ContextBudgetCalculator(
        model_context_window=18000,
        max_output_tokens=2000,
        context_safety_margin=300,
        summary_layer1_ratio=0.7,
    ).calculate(
        system_tokens=2500,
        current_user_tokens=2000,
        evidence_tokens=3000,
        summary_tokens=1000,
        react_peak_tokens=1550,
    )
    assert (budget.history_tokens, budget.layer1_tokens, budget.layer2_tokens) == (
        sample["expected"]["history_budget"],
        sample["expected"]["layer1_budget"],
        sample["expected"]["layer2_budget"],
    )
    source = [
        ContextMessage(1, "user", "最初登记订单 ORD-CH07-001", turn_index=1),
        ContextMessage(2, "assistant", "已记录订单信息", turn_index=1),
        ContextMessage(3, "user", "后来我想申请退货", turn_index=2),
        ContextMessage(4, "assistant", "我会核对政策", turn_index=2),
        ContextMessage(5, "user", "当前继续查询", turn_index=3),
        ContextMessage(6, "assistant", "仍在处理", turn_index=3),
    ]
    projection = ContextManager().build_projection(
        system_message=SystemMessage(content="stable system"),
        messages=source,
        summaries=["订单 ORD-CH07-001，用户诉求是确认是否可以退货"],
        current_user="最开始那个订单后来怎么说",
        evidence_text="退货政策：签收后七天内可申请",
        boundaries=ContextBoundaries(summary_upto_msg_id=2, layer1_from_msg_id=4),
        limits=ContextLimits(
            history_tokens=budget.history_tokens,
            layer1_tokens=budget.layer1_tokens,
            layer2_tokens=budget.layer2_tokens,
        ),
    )
    assert projection.model_ctx[0].content == "stable system"
    assert projection.model_ctx[-2].content == "最开始那个订单后来怎么说"
    assert "ORD-CH07-001" in projection.model_ctx[-1].content
    assert "退货政策" in projection.model_ctx[-1].content
    assert projection.model_ctx.index(projection.model_ctx[-2]) < projection.model_ctx.index(projection.model_ctx[-1])
    assert sample["expected"]["follow_up_contains"] in projection.model_ctx[-1].content


class _BlockingSummaryModel:
    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def ainvoke(self, _messages):
        self.started.set()
        await self.release.wait()
        return type("Response", (), {"content": "订单 ORD-CH07-001 的诉求是确认退货"})()


@pytest_asyncio.fixture
async def acceptance_db():
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    yield factory
    await engine.dispose()


@pytest.mark.asyncio
async def test_summary_schedule_returns_before_model_and_appends_after_release(acceptance_db):
    model = _BlockingSummaryModel()
    async with acceptance_db() as session:
        row = Conversation(session_id="ctx-summary-001", user_id="visitor-demo")
        session.add(row)
        await session.commit()
        conversation_id = row.id
    service = SummaryService(
        model=model,
        session_factory=acceptance_db,
        layer2_budget=1,
        trigger_ratio=0,
    )
    messages = [
        ContextMessage(1, "user", "订单 ORD-CH07-001 能退吗", turn_index=1),
        ContextMessage(2, "assistant", "我来核对退货政策", turn_index=1),
    ]
    assert service.schedule(conversation_id, messages=messages, from_msg_id=1, upto_msg_id=2)
    await asyncio.wait_for(model.started.wait(), timeout=1)
    model.release.set()
    await service.wait_for_tasks()
    async with acceptance_db() as session:
        row = await session.get(Conversation, conversation_id)
        assert row.summary_upto_msg_id == 2
        assert "ORD-CH07-001" in (row.summary or "")


@pytest.mark.asyncio
async def test_visitor_sessions_are_isolated(acceptance_db):
    first = _sample("visitor_a_session")
    second = _sample("visitor_b_session")
    async with acceptance_db() as session:
        a = Conversation(session_id=first["session_id"], user_id=first["visitor_id"])
        b = Conversation(session_id=second["session_id"], user_id=second["visitor_id"])
        session.add_all([a, b])
        await session.commit()
        repo = ConversationRepository(session)
        assert [item.session_id for item in await repo.list_for_visitor("visitor-a")] == [first["session_id"]]
        assert [item.session_id for item in await repo.list_for_visitor("visitor-b")] == [second["session_id"]]
