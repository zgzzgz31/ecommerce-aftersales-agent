"""Behavior tests for knowledge persistence repositories."""

import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.knowledge.schemas import KnowledgeCandidate
from app.models.db_models import KnowledgeChunk
from app.repositories.knowledge_job_repo import KnowledgeJobRepository
from app.repositories.knowledge_repo import KnowledgeRepository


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


def candidate(answer: str) -> KnowledgeCandidate:
    return KnowledgeCandidate(
        category="退货政策",
        questions="如何退货",
        answer=answer,
        section_path="policies/returns.md > 退货政策",
        content_type="policy",
        is_key_clause=True,
    )


@pytest.mark.asyncio
async def test_add_candidates_and_link_in_order_after_caller_flush(session_factory):
    """A missing caller flush would leave neighbor links without database IDs."""
    async with session_factory() as session:
        repo = KnowledgeRepository(session)
        rows = await repo.add_candidates([candidate("第一条。"), candidate("第二条。")])

        assert [row.id for row in rows] == [None, None]
        await session.flush()
        await repo.link_in_order(rows)
        await session.commit()

    async with session_factory() as session:
        stored = (await session.execute(select(KnowledgeChunk).order_by(KnowledgeChunk.id))).scalars().all()

    assert [row.answer for row in stored] == ["第一条。", "第二条。"]
    assert stored[0].next_chunk_id == stored[1].id
    assert stored[1].prev_chunk_id == stored[0].id
    assert stored[0].prev_chunk_id is None
    assert stored[1].next_chunk_id is None


@pytest.mark.asyncio
async def test_pending_done_and_dialogue_queries_keep_caller_transaction_control(session_factory):
    """A repository commit or wrong status filter would leak unacknowledged chunks."""
    async with session_factory() as session:
        repo = KnowledgeRepository(session)
        rows = await repo.add_candidates(
            [
                candidate("文档一。"),
                candidate("文档二。"),
                KnowledgeCandidate(
                    category="对话",
                    questions="对话问题",
                    answer="对话回答。",
                    content_type="dialogue_qa",
                ),
            ]
        )
        await session.flush()
        ids = [row.id for row in rows]
        await repo.mark_vectorized([rows[1]])
        await session.rollback()

    async with session_factory() as session:
        assert await session.scalar(select(KnowledgeChunk.id)) is None

    async with session_factory.begin() as session:
        repo = KnowledgeRepository(session)
        rows = await repo.add_candidates(
            [
                candidate("文档一。"),
                candidate("文档二。"),
                KnowledgeCandidate(
                    category="对话",
                    questions="对话问题",
                    answer="对话回答。",
                    content_type="dialogue_qa",
                ),
            ]
        )
        await session.flush()
        ids = [row.id for row in rows]
        await repo.mark_vectorized([rows[1]])

    async with session_factory() as session:
        repo = KnowledgeRepository(session)
        pending = await repo.list_pending(after_id=ids[0], limit=10)
        done = await repo.get_done_by_ids([ids[0], ids[1], ids[2]])
        dialogue = await repo.list_dialogue_qa()

    assert [row.id for row in pending] == [ids[2]]
    assert list(done) == [ids[1]]
    assert done[ids[1]].vector_id == str(ids[1])
    assert [row.id for row in dialogue] == [ids[2]]


@pytest.mark.asyncio
async def test_checkpoint_upsert_updates_existing_row_without_committing(session_factory):
    """A repository-owned commit would make a caller rollback unable to undo a checkpoint."""
    async with session_factory() as session:
        jobs = KnowledgeJobRepository(session)
        await jobs.upsert("ingest-docs", "policies/returns.md", cursor_value=10, source_version="v1")
        await session.commit()

    async with session_factory() as session:
        jobs = KnowledgeJobRepository(session)
        await jobs.upsert("ingest-docs", "policies/returns.md", cursor_value=20, source_version="v2")
        await session.rollback()

    async with session_factory() as session:
        checkpoint = await KnowledgeJobRepository(session).get("ingest-docs", "policies/returns.md")

    assert checkpoint.cursor_value == 10
    assert checkpoint.source_version == "v1"


@pytest.mark.asyncio
async def test_get_context_returns_only_authoritative_excerpt_fields(session_factory):
    async with session_factory.begin() as session:
        repo = KnowledgeRepository(session)
        rows = await repo.add_candidates(
            [candidate("前一块。"), candidate("当前块。"), candidate("后一块。")]
        )
        await session.flush()
        await repo.link_in_order(rows)
        current_id = rows[1].id

    async with session_factory() as session:
        context = await KnowledgeRepository(session).get_context(current_id)

    assert context is not None
    assert context.previous is not None and context.previous.answer == "前一块。"
    assert context.current.answer == "当前块。"
    assert context.next is not None and context.next.answer == "后一块。"
    assert set(context.current.model_dump()) == {
        "id",
        "section_path",
        "content_type",
        "question",
        "answer",
    }
