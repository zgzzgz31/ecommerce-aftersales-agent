"""Behavior tests for recoverable pending knowledge vectorization."""

import logging
from types import SimpleNamespace

import pytest
import pytest_asyncio
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.knowledge.vectorization import PendingVectorizer, VectorizationError
from app.knowledge.retrieval import RetrievalService
from app.knowledge.schemas import QueryUnderstanding
from app.knowledge.text import format_embedding_text
from app.models.db_models import KnowledgeChunk
from knowledge_runtime.schemas import KnowledgeUpsertItem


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


async def seed_pending(session_factory, count: int) -> list[int]:
    async with session_factory.begin() as session:
        rows = [
            KnowledgeChunk(
                category=f"category-{index}",
                questions=f"question-{index}",
                answer=f"answer-{index}",
            )
            for index in range(count)
        ]
        session.add_all(rows)
        await session.flush()
        return [row.id for row in rows]


async def load_chunks(session_factory) -> list[KnowledgeChunk]:
    async with session_factory() as session:
        return list(
            (await session.execute(select(KnowledgeChunk).order_by(KnowledgeChunk.id)))
            .scalars()
        )


async def pending_ids(session_factory) -> list[int]:
    async with session_factory() as session:
        return list(
            (
                await session.scalars(
                    select(KnowledgeChunk.id)
                    .where(KnowledgeChunk.vectorize_status == "pending")
                    .order_by(KnowledgeChunk.id)
                )
            ).all()
        )


class FakeRuntimeClient:
    def __init__(self, acknowledged: list[int]):
        self.acknowledged = acknowledged
        self.requested_ids: list[list[int]] = []

    async def upsert(self, items: list[KnowledgeUpsertItem]) -> list[int]:
        self.requested_ids.append([item.id for item in items])
        return self.acknowledged


class IdempotentFakeRuntime:
    def __init__(self):
        self.unique_ids: set[int] = set()
        self.upsert_calls: list[list[int]] = []

    async def upsert(self, items: list[KnowledgeUpsertItem]) -> list[int]:
        ids = [item.id for item in items]
        self.upsert_calls.append(ids)
        self.unique_ids.update(ids)
        return ids


class FailOnCallRuntime:
    def __init__(self, fail_on_call: int):
        self.fail_on_call = fail_on_call
        self.requested_ids: list[list[int]] = []

    async def upsert(self, items: list[KnowledgeUpsertItem]) -> list[int]:
        ids = [item.id for item in items]
        self.requested_ids.append(ids)
        if len(self.requested_ids) == self.fail_on_call:
            raise RuntimeError("runtime failed")
        return ids


class InjectedCrash(Exception):
    pass


@pytest.mark.asyncio
async def test_vectorizes_pending_rows_in_order_and_reports_completed_count(session_factory):
    """A missing cursor advance or commit would leave a requested row pending."""
    ids = await seed_pending(session_factory, 3)
    runtime = IdempotentFakeRuntime()

    stats = await PendingVectorizer(session_factory, runtime, batch_size=2).run()

    rows = await load_chunks(session_factory)
    assert stats.done == 3
    assert runtime.upsert_calls == [ids[:2], ids[2:]]
    assert [(row.vector_id, row.vectorize_status) for row in rows] == [
        (str(item_id), "done") for item_id in ids
    ]


@pytest.mark.asyncio
async def test_vectorizer_copies_locked_snapshot_metadata_into_upsert_items(session_factory):
    ids = await seed_pending(session_factory, 1)
    captured: list[KnowledgeUpsertItem] = []

    class RecordingRuntime:
        async def upsert(self, items: list[KnowledgeUpsertItem]) -> list[int]:
            captured.extend(items)
            return [item.id for item in items]

    async with session_factory.begin() as session:
        row = await session.get(KnowledgeChunk, ids[0])
        row.category = "shipping"
        row.content_type = "manual"
        row.is_key_clause = True
        row.section_path = "shipping > fee details"
        row.questions = "fees?"
        row.answer = "8"

    await PendingVectorizer(session_factory, RecordingRuntime(), 1).run()

    assert captured[0].model_dump() == {
        "id": ids[0],
        "text": format_embedding_text(SimpleNamespace(
            category="shipping", questions="fees?", answer="8"
        )),
        "category": "shipping",
        "content_type": "manual",
        "is_key_clause": True,
        "section_path": "shipping > fee details",
    }


@pytest.mark.asyncio
async def test_only_acknowledged_ids_become_done(session_factory):
    """Marking every requested ID after a partial runtime acknowledgement loses recovery work."""
    ids = await seed_pending(session_factory, 3)
    runtime = FakeRuntimeClient(acknowledged=ids[:2])

    with pytest.raises(VectorizationError, match="acknowledgements"):
        await PendingVectorizer(session_factory, runtime, batch_size=3).run()

    rows = await load_chunks(session_factory)
    assert [(row.id, row.vectorize_status) for row in rows] == [
        (ids[0], "pending"), (ids[1], "pending"), (ids[2], "pending")
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("acknowledged", [[1, 2, 3, 999], [1, 1, 2], [2, 1]])
async def test_inexact_acknowledgements_do_not_mark_any_rows_done(session_factory, acknowledged):
    ids = await seed_pending(session_factory, 3)
    translated = [ids[index - 1] if index <= len(ids) else index for index in acknowledged]
    runtime = FakeRuntimeClient(acknowledged=translated)

    with pytest.raises(VectorizationError, match="acknowledgements"):
        await PendingVectorizer(session_factory, runtime, batch_size=3).run()

    assert await pending_ids(session_factory) == ids


@pytest.mark.asyncio
async def test_crash_after_milvus_before_mysql_recovers_without_duplicate(session_factory):
    """A crash between stores must leave MySQL pending so the same primary keys are retried."""
    ids = await seed_pending(session_factory, 2)
    runtime = IdempotentFakeRuntime()

    def crash(_ids):
        raise InjectedCrash("after Milvus upsert")

    with pytest.raises(InjectedCrash):
        await PendingVectorizer(session_factory, runtime, 2).run(after_upsert_hook=crash)

    assert await pending_ids(session_factory) == ids
    await PendingVectorizer(session_factory, runtime, 2).run()
    assert await pending_ids(session_factory) == []
    assert runtime.unique_ids == set(ids)
    assert runtime.upsert_calls == [ids, ids]


@pytest.mark.asyncio
async def test_later_batch_failure_keeps_earlier_batch_done(session_factory):
    """One transaction spanning all batches would roll back acknowledged earlier work."""
    ids = await seed_pending(session_factory, 4)
    runtime = FailOnCallRuntime(fail_on_call=2)

    with pytest.raises(RuntimeError, match="runtime failed"):
        await PendingVectorizer(session_factory, runtime, batch_size=2).run()

    rows = await load_chunks(session_factory)
    assert runtime.requested_ids[0] == sorted(ids[:2])
    assert [row.vectorize_status for row in rows] == ["done", "done", "pending", "pending"]


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["category", "questions", "answer"])
async def test_concurrent_canonical_edit_remains_pending_and_hidden(session_factory, field):
    """An ID-only acknowledgement exposes a vector computed from obsolete content."""
    ids = await seed_pending(session_factory, 1)

    class EditingRuntime:
        async def upsert(self, items):
            async with session_factory.begin() as session:
                await session.execute(
                    update(KnowledgeChunk).where(KnowledgeChunk.id == ids[0]).values(
                        **{field: "changed", "vectorize_status": "pending", "vector_id": None}
                    )
                )
            return ids

        async def search(self, request):
            return [SimpleNamespace(id=ids[0], score=1.0)]

    class Understanding:
        async def understand(self, raw_query, allowed):
            return QueryUnderstanding(canonical_query=raw_query)

    runtime = EditingRuntime()
    stats = await PendingVectorizer(session_factory, runtime, 1).run()
    row = (await load_chunks(session_factory))[0]
    assert (row.vectorize_status, row.vector_id, stats.done) == ("pending", None, 0)
    async with session_factory() as session:
        result = await RetrievalService(
            session=session,
            runtime=runtime,
            understanding=Understanding(),
            dense_top_k=50,
            bm25_top_k=50,
            top_k=10,
            min_score=0.5,
        ).query("question")
        assert result.status == "low_confidence"
        assert result.reason == "no_authoritative_evidence"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("content_type", "policy"),
        ("is_key_clause", True),
        ("section_path", "shipping > updated fee details"),
    ],
)
async def test_concurrent_metadata_edit_remains_pending(session_factory, field, value):
    """A stale runtime metadata upsert must not acknowledge newer SQL metadata."""
    ids = await seed_pending(session_factory, 1)

    class EditingRuntime:
        async def upsert(self, items):
            async with session_factory.begin() as session:
                await session.execute(
                    update(KnowledgeChunk)
                    .where(KnowledgeChunk.id == ids[0])
                    .values(**{field: value})
                )
            return ids

    stats = await PendingVectorizer(session_factory, EditingRuntime(), 1).run()

    row = (await load_chunks(session_factory))[0]
    assert (row.vectorize_status, row.vector_id, stats.done) == ("pending", None, 0)


@pytest.mark.asyncio
async def test_vectorization_audits_retry_ids_without_content(session_factory, caplog):
    """Removing batch and missing-ID audit records makes partial retries untraceable."""
    ids = await seed_pending(session_factory, 2)
    with caplog.at_level(logging.INFO, logger="app.knowledge.vectorization"):
        with pytest.raises(VectorizationError):
            await PendingVectorizer(session_factory, FakeRuntimeClient(ids[:1]), 2).run()
    records = [record for record in caplog.records if record.name == "app.knowledge.vectorization"]
    assert any(getattr(record, "chunk_ids", None) == ids for record in records)
    assert any(getattr(record, "retry_ids", None) == ids for record in records)
    assert all(getattr(record, "batch_no", None) for record in records)
    assert "answer-0" not in caplog.text
    assert "question-0" not in caplog.text


@pytest.mark.asyncio
async def test_vectorization_audits_all_retry_ids_on_runtime_failure(session_factory, caplog):
    """A failed remote request still needs recoverable batch IDs without exception payloads."""
    ids = await seed_pending(session_factory, 2)
    with caplog.at_level(logging.INFO, logger="app.knowledge.vectorization"):
        with pytest.raises(RuntimeError):
            await PendingVectorizer(session_factory, FailOnCallRuntime(1), 2).run()
    assert any(getattr(record, "retry_ids", None) == ids for record in caplog.records)
    assert await pending_ids(session_factory) == ids


@pytest.mark.asyncio
async def test_stale_worker_cannot_leave_newer_content_done_after_overwriting_vector(session_factory):
    """A late old-vector upsert must hide newer SQL content already marked done by another worker."""
    ids = await seed_pending(session_factory, 1)

    class SupersededRuntime:
        async def upsert(self, items):
            async with session_factory.begin() as session:
                await session.execute(update(KnowledgeChunk).where(KnowledgeChunk.id == ids[0]).values(
                    answer="new answer", vectorize_status="done", vector_id=str(ids[0])
                ))
            return ids

    stats = await PendingVectorizer(session_factory, SupersededRuntime(), 1).run()
    assert stats.done == 0
    assert await pending_ids(session_factory) == ids
