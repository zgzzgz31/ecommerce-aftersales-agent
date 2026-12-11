"""Behavior tests for ch04 persistence and authoritative chunk context."""

import asyncio

from datetime import datetime

import pytest
import pytest_asyncio
from sqlalchemy import func, select
from sqlalchemy.dialects import mysql
from sqlalchemy.exc import StatementError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.knowledge.schemas import FaithCaseFailure
from app.models.db_models import Conversation, FaithCase, KnowledgeChunk, LowConfidenceQuestion
from app.repositories.faith_case_repo import FaithCaseRepository, build_mysql_upsert
from app.repositories.knowledge_repo import KnowledgeRepository
from app.repositories.low_confidence_repo import LowConfidenceRepository


@pytest_asyncio.fixture
async def engine():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture
async def session_factory(engine):
    return async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


def failure(eval_id: str, *, answer: str = "unsupported", reason: str = "missing"):
    return FaithCaseFailure(
        eval_id=eval_id,
        bucket="A_policy",
        query="退款多久到账",
        strategy="hybrid_rerank",
        answer=answer,
        reason=reason,
        citations=[{"n": 1, "chunk_id": 7}],
        judge_model="configured-model",
    )


@pytest.mark.asyncio
async def test_low_confidence_keeps_each_raw_user_wording_without_committing(session_factory):
    async with session_factory() as session:
        conversation = Conversation(session_id="lcq-source")
        session.add(conversation)
        await session.flush()
        repo = LowConfidenceRepository(session)

        first = await repo.add(
            conversation_id=conversation.id,
            raw_question="这玩意到底啥时候到啊",
            source="self_check",
            reason="证据没有具体订单物流",
        )
        second = await repo.add(
            conversation_id=conversation.id,
            raw_question="这玩意到底啥时候到啊",
            source="self_check",
            reason="证据没有具体订单物流",
        )

        assert first.raw_question == "这玩意到底啥时候到啊"
        assert first.id is not None
        assert first.id != second.id
        await session.rollback()

    async with session_factory() as session:
        assert await session.scalar(select(func.count(LowConfidenceQuestion.id))) == 0


@pytest.mark.asyncio
async def test_low_confidence_source_uses_the_fixed_allowlist(session_factory):
    async with session_factory() as session:
        repo = LowConfidenceRepository(session)
        for source in ("retrieval_low_conf", "self_check", "user_feedback"):
            await repo.add(None, source, source, None)
        await session.flush()

        with pytest.raises(StatementError):
            await repo.add(None, "unsupported", "other", None)

        valid = await repo.add(None, "仍可写入", "self_check", None)
        assert valid.id is not None


def test_mysql_faith_upsert_compiles_recurrence_semantics():
    statement = build_mysql_upsert(
        failure("A03"), datetime(2026, 9, 19, 12, 0, 0)
    )
    sql = str(statement.compile(dialect=mysql.dialect()))
    update_sql = sql.split("ON DUPLICATE KEY UPDATE", maxsplit=1)[1]

    assert "seen_count = (faith_cases.seen_count + %s)" in update_sql
    assert "status = %s" in update_sql
    assert "resolution = %s" in update_sql
    assert "resolved_at" not in update_sql


@pytest.mark.asyncio
async def test_faith_case_recurrence_reopens_resolved_row_once(session_factory):
    fixed_time = datetime(2026, 9, 1, 12, 0, 0)
    async with session_factory() as session:
        repo = FaithCaseRepository(session)
        first = await repo.record_failure(failure("A01"))
        await session.flush()
        first.status = "已解决"
        first.resolution = "补充政策"
        first.resolved_at = fixed_time

        again = await repo.record_failure(
            failure("A01", answer="new bad answer", reason="still unsupported")
        )

        assert again.id == first.id
        assert again.seen_count == 2
        assert again.status == "未解决"
        assert again.resolution is None
        assert again.resolved_at == fixed_time
        assert again.answer == "new bad answer"
        assert again.reason == "still unsupported"
        await session.commit()

    async with session_factory() as session:
        rows = list((await session.scalars(select(FaithCase))).all())
        assert len(rows) == 1
        assert rows[0].seen_count == 2


@pytest.mark.asyncio
async def test_faith_case_repository_does_not_commit_caller_transaction(session_factory):
    async with session_factory() as session:
        await FaithCaseRepository(session).record_failure(failure("A02"))
        await session.rollback()

    async with session_factory() as session:
        assert await session.scalar(select(func.count(FaithCase.id))) == 0


@pytest.mark.asyncio
async def test_portable_recurrence_handles_concurrent_first_writes(tmp_path):
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{(tmp_path / 'faith.db').as_posix()}",
        connect_args={"timeout": 5},
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def record_once(answer: str):
        async with factory.begin() as session:
            return await FaithCaseRepository(session).record_failure(
                failure("A-concurrent", answer=answer)
            )

    try:
        await asyncio.gather(record_once("first"), record_once("second"))
        async with factory() as session:
            rows = list((await session.scalars(select(FaithCase))).all())
        assert len(rows) == 1
        assert rows[0].seen_count == 2
        assert rows[0].answer in {"first", "second"}
    finally:
        await engine.dispose()


@pytest.mark.asyncio
async def test_knowledge_context_and_filter_values_use_authoritative_rows(session_factory):
    async with session_factory.begin() as session:
        rows = [
            KnowledgeChunk(
                category="配送服务",
                questions="前置问题",
                answer="前置原文",
                section_path="配送服务 > 前置",
                content_type="manual",
            ),
            KnowledgeChunk(
                category="配送服务",
                questions="运费怎么收",
                answer="普通订单运费为 8 元。",
                section_path="配送服务 > 运费说明",
                content_type="manual",
            ),
            KnowledgeChunk(
                category="售后政策",
                questions="后置问题",
                answer="后置原文",
                section_path="售后政策 > 其他",
                content_type=None,
            ),
        ]
        session.add_all(rows)
        await session.flush()
        rows[1].prev_chunk_id = rows[0].id
        rows[1].next_chunk_id = rows[2].id
        current_id = rows[1].id

    async with session_factory() as session:
        repo = KnowledgeRepository(session)
        context = await repo.get_context(current_id)
        values = await repo.list_filter_values()

    assert context is not None
    assert context.current.question == "运费怎么收"
    assert context.current.answer == "普通订单运费为 8 元。"
    assert context.previous is not None and context.previous.answer == "前置原文"
    assert context.next is not None and context.next.answer == "后置原文"
    assert values.categories == frozenset({"配送服务", "售后政策"})
    assert values.content_types == frozenset({"manual"})


@pytest.mark.asyncio
async def test_unknown_chunk_has_no_context(session_factory):
    async with session_factory() as session:
        assert await KnowledgeRepository(session).get_context(999999) is None
