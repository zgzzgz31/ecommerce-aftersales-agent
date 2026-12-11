"""Topic persistence contract against a database enforcing foreign keys."""

import pytest
import pytest_asyncio
from sqlalchemy import event, func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models.db_models import LowConfidenceQuestion, TopicClassification
from app.repositories.topic_classification_repo import TopicClassificationRepository


@pytest_asyncio.fixture
async def factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)

    @event.listens_for(engine.sync_engine, "connect")
    def foreign_keys(connection, _):
        connection.execute("PRAGMA foreign_keys=ON")

    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


async def add_question(factory, text="Where is my parcel?"):
    async with factory.begin() as db:
        question = LowConfidenceQuestion(raw_question=text, source="self_check")
        db.add(question)
        await db.flush()
        return question.id


@pytest.mark.asyncio
async def test_idempotent_multilabel_summary_and_question_rows(factory):
    question_id = await add_question(factory)
    async with factory.begin() as db:
        repo = TopicClassificationRepository(db)
        assert [q.id for q in await repo.pending()] == [question_id]
        assert await repo.save_batch([{"question_id": question_id, "labels": ["物流", "运费"]}]) == 1
        assert await repo.save_batch([{"question_id": question_id, "labels": ["退换货"]}]) == 0
        summary = await repo.summary()
        assert summary["total_questions"] == 1
        assert summary["classified_questions"] == 1
        assert summary["pending_questions"] == 0
        assert summary["label_assignments"] == 2
        assert len(summary["counts"]) == 17
        assert next(x["count"] for x in summary["counts"] if x["label"] == "物流") == 1
        assert next(x["count"] for x in summary["counts"] if x["label"] == "运费") == 1
        result = await repo.questions("物流", 10, 0)
        assert result["total"] == 1
        assert result["items"][0]["question_id"] == question_id
        assert result["items"][0]["raw_question"] == "Where is my parcel?"
        assert result["items"][0]["labels"] == ["物流", "运费"]
        assert result["items"][0]["source"] == "self_check"
        assert result["items"][0]["matched_review_id"] is None
        assert result["items"][0]["classified_at"] is not None
    async with factory() as db:
        assert await db.scalar(select(func.count()).select_from(TopicClassification)) == 1


@pytest.mark.asyncio
async def test_rejects_bad_labels_and_duplicate_ids_before_sql(factory):
    question_id = await add_question(factory)
    async with factory.begin() as db:
        repo = TopicClassificationRepository(db)
        for labels in (["unknown"], ["物流", "物流"], []):
            with pytest.raises(ValueError):
                await repo.save_batch([{"question_id": question_id, "labels": labels}])
        with pytest.raises(ValueError):
            await repo.save_batch([
                {"question_id": question_id, "labels": ["物流"]},
                {"question_id": question_id, "labels": ["运费"]},
            ])
        assert await repo.save_batch([{"question_id": 9999, "labels": ["物流"]}]) == 0
        assert await db.scalar(select(func.count()).select_from(TopicClassification)) == 0


@pytest.mark.asyncio
async def test_replace_only_when_explicit_and_pending_order(factory):
    first = await add_question(factory, "first")
    second = await add_question(factory, "second")
    async with factory.begin() as db:
        repo = TopicClassificationRepository(db)
        assert [q.id for q in await repo.pending(limit=1)] == [first]
        assert await repo.save_batch([{"question_id": first, "labels": ["物流"]}]) == 1
        assert [q.id for q in await repo.pending()] == [second]
        assert await repo.save_batch([{"question_id": first, "labels": ["运费"]}], replace_existing=True) == 1
        assert (await repo.summary())["label_assignments"] == 1
        assert (await repo.questions("物流", 10, 0))["total"] == 0
        assert (await repo.questions("运费", 10, 0))["total"] == 1
        assert await repo.save_batch([{"question_id": second, "labels": ["物流"]}]) == 1
        all_questions = await repo.questions("", 1, 1)
        assert all_questions["total"] == 2
        assert [item["question_id"] for item in all_questions["items"]] == [second]
