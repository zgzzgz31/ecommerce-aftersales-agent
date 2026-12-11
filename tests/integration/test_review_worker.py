from datetime import datetime, timedelta

import pytest
import pytest_asyncio
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models.db_models import BackgroundJob, KnowledgeChunk, LowConfidenceQuestion, ReviewQueue


@pytest_asyncio.fixture
async def session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    yield factory
    await engine.dispose()


class Normalizer:
    async def normalize(self, question, evidence, candidates=None):
        from app.knowledge.review_normalization import NormalizedReviewQuestion

        return NormalizedReviewQuestion(
            normalized_question="商品保修期是多久？",
            suggested_answer="保修期以商品页面说明为准。",
            duplicate_candidate_id=41,
        )


class FakeRuntime:
    def __init__(self, *, fail: bool = False):
        self.fail = fail
        self.calls = []

    async def upsert(self, items):
        self.calls.append(items)
        if self.fail:
            raise RuntimeError("runtime unavailable")
        return [item.id for item in items]


class TargetDoneThenFailRuntime:
    def __init__(self, session_factory, target_id):
        self.session_factory = session_factory
        self.target_id = target_id

    async def upsert(self, items):
        async with self.session_factory.begin() as session:
            target = await session.get(KnowledgeChunk, self.target_id)
            target.vector_id = str(target.id)
            target.vectorize_status = "done"
        raise RuntimeError("unrelated chunk failed")


@pytest.mark.asyncio
async def test_review_vectorize_job_marks_publication_done(session_factory):
    from app.jobs.runner import create_job_runner
    from app.repositories.background_job_repo import BackgroundJobRepository

    async with session_factory.begin() as session:
        review = ReviewQueue(
            normalized_question="published question", review_status="通过",
            approved_category="support", approved_answer="approved", publish_status="pending",
        )
        session.add(review)
        await session.flush()
        chunk = KnowledgeChunk(
            category="support", questions="published question", answer="approved",
            content_type="review_qa", vectorize_status="pending",
        )
        session.add(chunk)
        await session.flush()
        review.published_chunk_id = chunk.id
        await BackgroundJobRepository(session).enqueue(
            "vectorize_pending", {"review_id": review.id, "chunk_id": chunk.id},
            f"vectorize_review:{review.id}", "admin_review",
        )

    runner = create_job_runner(session_factory, vectorizer=__import__("app.knowledge.vectorization", fromlist=["PendingVectorizer"]).PendingVectorizer(session_factory, FakeRuntime(), 10))
    assert await runner.run_once() is True
    async with session_factory() as session:
        review = await session.get(ReviewQueue, review.id)
        chunk = await session.get(KnowledgeChunk, review.published_chunk_id)
        job = await session.scalar(select(BackgroundJob))
        assert review.publish_status == "done"
        assert review.publish_error is None
        assert chunk.vectorize_status == "done"
        assert job.status == "succeeded"


@pytest.mark.asyncio
async def test_review_vectorize_job_marks_publication_failed_and_retries(session_factory):
    from app.jobs.runner import create_job_runner
    from app.repositories.background_job_repo import BackgroundJobRepository
    from app.knowledge.vectorization import PendingVectorizer

    async with session_factory.begin() as session:
        review = ReviewQueue(
            normalized_question="failed question", review_status="通过",
            approved_category="support", approved_answer="approved", publish_status="pending",
        )
        session.add(review)
        await session.flush()
        chunk = KnowledgeChunk(
            category="support", questions="failed question", answer="approved",
            content_type="review_qa", vectorize_status="pending",
        )
        session.add(chunk)
        await session.flush()
        review.published_chunk_id = chunk.id
        await BackgroundJobRepository(session).enqueue(
            "vectorize_pending", {"review_id": review.id, "chunk_id": chunk.id},
            f"vectorize_review:{review.id}", "admin_review",
        )

    runner = create_job_runner(session_factory, vectorizer=PendingVectorizer(session_factory, FakeRuntime(fail=True), 10))
    assert await runner.run_once() is True
    async with session_factory() as session:
        review = await session.get(ReviewQueue, review.id)
        chunk = await session.get(KnowledgeChunk, review.published_chunk_id)
        job = await session.scalar(select(BackgroundJob))
        assert review.publish_status == "failed"
        assert review.publish_error == "RuntimeError"
        assert chunk.vectorize_status == "pending"
        assert job.status == "queued"
        assert job.attempts == 1


@pytest.mark.asyncio
async def test_review_vectorize_failure_after_target_done_keeps_review_done(session_factory):
    from app.jobs.runner import create_job_runner
    from app.repositories.background_job_repo import BackgroundJobRepository
    from app.knowledge.vectorization import PendingVectorizer

    async with session_factory.begin() as session:
        review = ReviewQueue(
            normalized_question="target question", review_status="通过",
            approved_category="support", approved_answer="approved", publish_status="pending",
        )
        session.add(review)
        await session.flush()
        target = KnowledgeChunk(
            category="support", questions="target question", answer="approved",
            content_type="review_qa", vectorize_status="pending",
        )
        unrelated = KnowledgeChunk(
            category="support", questions="unrelated", answer="answer",
            content_type="dialogue_qa", vectorize_status="pending",
        )
        session.add_all([target, unrelated])
        await session.flush()
        review.published_chunk_id = target.id
        await BackgroundJobRepository(session).enqueue(
            "vectorize_pending", {"review_id": review.id, "chunk_id": target.id},
            f"vectorize_review:{review.id}", "admin_review",
        )

    runtime = TargetDoneThenFailRuntime(session_factory, target.id)
    runner = create_job_runner(session_factory, vectorizer=PendingVectorizer(session_factory, runtime, 10))
    assert await runner.run_once() is True
    async with session_factory() as session:
        review = await session.get(ReviewQueue, review.id)
        target = await session.get(KnowledgeChunk, target.id)
        job = await session.scalar(select(BackgroundJob))
        assert review.publish_status == "done"
        assert review.publish_error is None
        assert target.vectorize_status == "done"
        assert job.status == "queued"


@pytest.mark.asyncio
async def test_batch_links_only_unmatched_rows_and_counts_each_source_once(session_factory):
    from app.jobs.runner import process_low_confidence_batch

    async with session_factory.begin() as session:
        session.add(ReviewQueue(id=41, normalized_question="商品保修期是多久？", occurrence_count=3))
        session.add_all([
            LowConfidenceQuestion(raw_question="保固有幾年？", source="retrieval_low_conf", retrieved_chunks=[]),
            LowConfidenceQuestion(raw_question="保修到什么时候？", source="self_check", retrieved_chunks=[]),
            LowConfidenceQuestion(raw_question="已处理", source="self_check", matched_review_id=41),
        ])

    result = await process_low_confidence_batch(session_factory, Normalizer(), limit=10)
    assert result.processed == 2
    async with session_factory() as session:
        queue = await session.get(ReviewQueue, 41)
        rows = (await session.scalars(select(LowConfidenceQuestion).order_by(LowConfidenceQuestion.id))).all()
        assert queue.occurrence_count == 5
        assert [row.matched_review_id for row in rows] == [41, 41, 41]
        assert [row.processing_status for row in rows] == ["done", "done", "pending"]
    assert (await process_low_confidence_batch(session_factory, Normalizer(), limit=10)).processed == 0
    async with session_factory() as session:
        assert (await session.get(ReviewQueue, 41)).occurrence_count == 5


@pytest.mark.asyncio
async def test_queue_upsert_and_source_link_roll_back_together(session_factory, monkeypatch):
    from app.jobs.runner import process_low_confidence_batch
    from app.repositories.review_queue_repo import ReviewQueueRepository

    async with session_factory.begin() as session:
        session.add(ReviewQueue(id=41, normalized_question="商品保修期是多久？", occurrence_count=3))
        session.add(LowConfidenceQuestion(raw_question="保固多久？", source="retrieval_low_conf"))

    original = ReviewQueueRepository.upsert

    async def fail_after_upsert(self, normalized_question, suggested_answer, candidate_id=None):
        await original(self, normalized_question, suggested_answer, candidate_id)
        raise RuntimeError("forced rollback")

    monkeypatch.setattr(ReviewQueueRepository, "upsert", fail_after_upsert)
    with pytest.raises(RuntimeError, match="forced rollback"):
        await process_low_confidence_batch(session_factory, Normalizer(), limit=1)

    async with session_factory() as session:
        queue = await session.get(ReviewQueue, 41)
        assert queue.occurrence_count == 3
        row = await session.scalar(select(LowConfidenceQuestion))
        assert row.matched_review_id is None
        assert row.processing_status == "pending"
        assert row.processing_lease_until is None

    monkeypatch.undo()
    recovered = await process_low_confidence_batch(session_factory, Normalizer(), limit=1)
    assert recovered.processed == 1
    async with session_factory() as session:
        assert (await session.get(ReviewQueue, 41)).occurrence_count == 4
        row = await session.scalar(select(LowConfidenceQuestion))
        assert row.matched_review_id == 41
        assert row.processing_status == "done"


@pytest.mark.asyncio
async def test_new_worker_id_reclaims_expired_job_after_worker_restart(session_factory):
    from app.jobs.runner import JobRunner
    from app.repositories.background_job_repo import BackgroundJobRepository
    from app.models.db_models import BackgroundJob

    old_lease_start = datetime.utcnow() - timedelta(minutes=5)
    async with session_factory.begin() as session:
        job = await BackgroundJobRepository(session).enqueue("test", {"value": 7}, "restart-test", "manual")
        job.available_at = old_lease_start - timedelta(seconds=1)
        first_claim = await BackgroundJobRepository(session).claim_one("worker-before-restart", old_lease_start)
        assert first_claim.id == job.id

    handled = []
    async def handler(payload):
        handled.append(payload["value"])

    restarted = JobRunner(session_factory, worker_id="worker-after-restart", handlers={"test": handler})
    assert await restarted.run_once() is True
    assert handled == [7]
    async with session_factory() as session:
        persisted = await session.get(BackgroundJob, job.id)
        assert persisted.attempts == 2
        assert persisted.status == "succeeded"
        assert persisted.lease_owner is None


@pytest.mark.asyncio
async def test_normalizer_failure_keeps_source_unlinked_with_retry_state(session_factory):
    from app.jobs.runner import process_low_confidence_batch

    class BrokenNormalizer:
        async def normalize(self, question, evidence, candidates=None):
            raise TimeoutError("provider timeout")

    async with session_factory.begin() as session:
        session.add(LowConfidenceQuestion(raw_question="何时到货？", source="retrieval_low_conf"))

    result = await process_low_confidence_batch(session_factory, BrokenNormalizer(), limit=1)
    assert result.failed == 1
    async with session_factory() as session:
        row = await session.scalar(select(LowConfidenceQuestion))
        assert row.matched_review_id is None
        assert row.processing_status == "pending"
        assert row.processing_attempts == 1
        assert row.processing_error == "TimeoutError"
        assert row.next_attempt_at > datetime.utcnow()


@pytest.mark.asyncio
async def test_review_queue_upsert_cannot_change_approved_or_rejected_rows(session_factory):
    from app.repositories.review_queue_repo import ReviewQueueRepository

    async with session_factory.begin() as session:
        session.add_all([
            ReviewQueue(id=52, normalized_question="已通过问题", occurrence_count=4, review_status="通过"),
            ReviewQueue(id=53, normalized_question="已驳回问题", occurrence_count=5, review_status="驳回"),
        ])

    async with session_factory.begin() as session:
        repo = ReviewQueueRepository(session)
        with pytest.raises(ValueError, match="no longer pending"):
            await repo.upsert("替换内容", "答案", candidate_id=52)
        replacement = await repo.upsert("已通过问题", "新答案")
        assert replacement.id not in {52, 53}

    async with session_factory() as session:
        approved = await session.get(ReviewQueue, 52)
        rejected = await session.get(ReviewQueue, 53)
        assert approved.occurrence_count == 4
        assert rejected.occurrence_count == 5
        pending = (await session.scalars(
            select(ReviewQueue).where(ReviewQueue.normalized_question == "已通过问题").order_by(ReviewQueue.id)
        )).all()
        assert [row.occurrence_count for row in pending] == [4, 1]


@pytest.mark.asyncio
async def test_late_normalizer_result_cannot_overwrite_newer_source_claim(session_factory):
    from app.jobs.runner import process_low_confidence_batch

    async with session_factory.begin() as session:
        session.add(LowConfidenceQuestion(raw_question="会被新 worker 接管", source="retrieval_low_conf"))

    class LateNormalizer:
        async def normalize(self, question, evidence, candidates=None):
            async with session_factory.begin() as session:
                row = await session.scalar(select(LowConfidenceQuestion).where(LowConfidenceQuestion.id == 1).with_for_update())
                row.processing_attempts = 2
                row.processing_status = "processing"
            from app.knowledge.review_normalization import NormalizedReviewQuestion

            return NormalizedReviewQuestion("不应写入", "不应写入", None)

    result = await process_low_confidence_batch(session_factory, LateNormalizer(), limit=1)
    assert result.processed == 0
    async with session_factory() as session:
        row = await session.scalar(select(LowConfidenceQuestion))
        assert row.matched_review_id is None
        assert row.processing_attempts == 2
        assert row.processing_status == "processing"
