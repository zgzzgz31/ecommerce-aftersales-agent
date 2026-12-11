import asyncio
from datetime import datetime, timedelta

import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models.db_models import BackgroundJob, LowConfidenceQuestion


@pytest_asyncio.fixture
async def session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    yield factory
    await engine.dispose()


@pytest.mark.asyncio
async def test_enqueue_is_idempotent_and_a_job_has_only_one_active_lease(session_factory):
    from app.repositories.background_job_repo import BackgroundJobRepository

    now = datetime.utcnow() + timedelta(seconds=1)
    async with session_factory.begin() as session:
        repo = BackgroundJobRepository(session)
        first = await repo.enqueue("review_low_confidence", {"limit": 20}, "daily:2026-10-18", "scheduled")
        duplicate = await repo.enqueue("review_low_confidence", {"limit": 1}, "daily:2026-10-18", "manual")
        assert duplicate.id == first.id

        claimed = await repo.claim_one("worker-a", now)
        assert claimed.id == first.id
        assert await repo.claim_one("worker-b", now) is None
        assert claimed.attempts == 1
        assert claimed.lease_owner == "worker-a"

    async with session_factory.begin() as session:
        reclaimed = await BackgroundJobRepository(session).claim_one(
            "worker-b", now + timedelta(minutes=3)
        )
        assert reclaimed.id == first.id
        assert reclaimed.attempts == 2
        assert reclaimed.lease_owner == "worker-b"


@pytest.mark.asyncio
async def test_failed_job_records_safe_error_and_bounded_retry(session_factory):
    from app.repositories.background_job_repo import BackgroundJobRepository

    now = datetime.utcnow() + timedelta(seconds=1)
    async with session_factory.begin() as session:
        repo = BackgroundJobRepository(session, max_attempts=2)
        job = await repo.enqueue("test", {}, None, "manual")
        claimed = await repo.claim_one("worker-a", now)
        await repo.fail(claimed.id, "worker-a", ValueError("private input: 13800138000"), now)
        assert claimed.status == "queued"
        assert claimed.error_summary == "ValueError"
        assert claimed.available_at > now

    async with session_factory.begin() as session:
        claimed_again = await BackgroundJobRepository(session, max_attempts=2).claim_one(
            "worker-a", now + timedelta(days=1)
        )
        await BackgroundJobRepository(session, max_attempts=2).fail(
            claimed_again.id, "worker-a", RuntimeError("provider unavailable"), now + timedelta(days=1)
        )
        assert claimed_again.status == "failed"
        assert claimed_again.error_summary == "RuntimeError"

    async with session_factory() as session:
        persisted = await session.scalar(select(BackgroundJob).where(BackgroundJob.id == job.id))
        assert persisted.attempts == 2
        assert "13800138000" not in persisted.error_summary


@pytest.mark.asyncio
async def test_vector_maintenance_is_daily_and_empty_pool_creates_no_review_job(session_factory):
    from app.jobs.runner import enqueue_maintenance_jobs

    await enqueue_maintenance_jobs(session_factory, datetime(2026, 10, 18, 0, 0, 5))
    await enqueue_maintenance_jobs(session_factory, datetime(2026, 10, 18, 23, 59, 55))
    async with session_factory() as session:
        jobs = list((await session.scalars(select(BackgroundJob).order_by(BackgroundJob.id))).all())
        assert len(jobs) == 1
        assert {job.idempotency_key for job in jobs} == {
            "vectorize:2026-10-18"
        }


@pytest.mark.asyncio
async def test_empty_string_is_a_idempotent_key_not_a_null_key(session_factory):
    from app.repositories.background_job_repo import BackgroundJobRepository

    async with session_factory.begin() as session:
        repo = BackgroundJobRepository(session)
        first = await repo.enqueue("test", {}, "", "manual")
        duplicate = await repo.enqueue("test", {"changed": True}, "", "manual")
        assert duplicate.id == first.id


@pytest.mark.asyncio
async def test_failed_review_batch_keeps_job_retryable(session_factory):
    from app.jobs.runner import create_job_runner
    from app.repositories.background_job_repo import BackgroundJobRepository

    class BrokenNormalizer:
        async def normalize(self, question, evidence, candidates=None):
            raise TimeoutError("provider timeout")

    async with session_factory.begin() as session:
        job = await BackgroundJobRepository(session).enqueue(
            "review_low_confidence", {"limit": 1}, "review:2026-10-18", "scheduled"
        )
        session.add(LowConfidenceQuestion(raw_question="无法回答的问题", source="retrieval_low_conf"))

    runner = create_job_runner(session_factory, normalizer=BrokenNormalizer(), vectorizer=object())
    assert await runner.run_once() is True
    async with session_factory() as session:
        persisted = await session.get(BackgroundJob, job.id)
        assert persisted.status == "queued"
        assert persisted.error_summary == "RetryableJobError"
        assert persisted.attempts == 1
        retry = await BackgroundJobRepository(session).enqueue(
            "review_low_confidence", {"limit": 2}, "review:2026-10-18", "scheduled"
        )
        assert retry.id == job.id


@pytest.mark.asyncio
async def test_scheduled_same_day_key_does_not_reset_terminal_failure(session_factory):
    from app.jobs.runner import enqueue_maintenance_jobs
    from app.repositories.background_job_repo import BackgroundJobRepository

    async with session_factory.begin() as session:
        job = await BackgroundJobRepository(session).enqueue(
            "review_low_confidence", {}, "review:2026-10-18", "scheduled"
        )
        job.status = "failed"
        job.attempts = 5
        job.error_summary = "RetryableJobError"
        job.completed_at = datetime(2026, 10, 18, 2, 0, 0)

    await enqueue_maintenance_jobs(session_factory, datetime(2026, 10, 18, 2, 1, 0))
    async with session_factory() as session:
        persisted = await session.get(BackgroundJob, job.id)
        assert persisted.status == "failed"
        assert persisted.attempts == 5


@pytest.mark.asyncio
async def test_daily_enqueue_does_not_revive_a_terminal_failed_job(session_factory):
    from app.repositories.background_job_repo import BackgroundJobRepository

    async with session_factory.begin() as session:
        repo = BackgroundJobRepository(session)
        job = await repo.enqueue("review_low_confidence", {}, "review:2026-10-18", "scheduled")
        job.status = "failed"
        job.attempts = 5
        job.error_summary = "RetryableJobError"
        job.completed_at = datetime(2026, 10, 18, 2, 0, 0)

    async with session_factory.begin() as session:
        same = await BackgroundJobRepository(session).enqueue(
            "review_low_confidence", {"limit": 99}, "review:2026-10-18", "scheduled"
        )
        assert same.id == job.id
        assert same.status == "failed"
        assert same.attempts == 5


@pytest.mark.asyncio
async def test_sqlite_concurrent_claims_have_one_winner(tmp_path):
    from app.repositories.background_job_repo import BackgroundJobRepository

    db_url = f"sqlite+aiosqlite:///{tmp_path / 'jobs.db'}"
    engine_a = create_async_engine(db_url)
    engine_b = create_async_engine(db_url)
    async with engine_a.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory_a = async_sessionmaker(engine_a, class_=AsyncSession, expire_on_commit=False)
    factory_b = async_sessionmaker(engine_b, class_=AsyncSession, expire_on_commit=False)
    async with factory_a.begin() as session:
        await BackgroundJobRepository(session).enqueue("test", {}, "sqlite-race", "manual")

    async def claim(factory, worker):
        async with factory.begin() as session:
            row = await BackgroundJobRepository(session).claim_one(worker, datetime.utcnow() + timedelta(seconds=1))
            return row.id if row else None

    claimed = await asyncio.gather(claim(factory_a, "a"), claim(factory_b, "b"))
    assert [winner for winner in claimed if winner is not None] == [1]
    await engine_a.dispose()
    await engine_b.dispose()


@pytest.mark.asyncio
async def test_new_source_is_scheduled_after_daily_job_already_succeeded(session_factory):
    from app.jobs.runner import enqueue_maintenance_jobs
    from app.repositories.background_job_repo import BackgroundJobRepository

    now = datetime.utcnow()
    async with session_factory.begin() as session:
        old = await BackgroundJobRepository(session).enqueue(
            'review_low_confidence', {}, f'review:{now.date()}', 'scheduled')
        old.status = 'succeeded'
        session.add(LowConfidenceQuestion(raw_question='快递可以送到火星么', source='retrieval_low_conf'))
    await enqueue_maintenance_jobs(session_factory, now)
    await enqueue_maintenance_jobs(session_factory, now + timedelta(seconds=2))
    async with session_factory() as session:
        jobs = list((await session.scalars(select(BackgroundJob).where(
            BackgroundJob.job_type == 'review_low_confidence', BackgroundJob.status == 'queued'))).all())
        assert len(jobs) == 1
        assert jobs[0].idempotency_key != f'review:{now.date()}'


@pytest.mark.asyncio
async def test_foreground_job_lane_can_process_while_evaluation_is_blocked(session_factory):
    from app.jobs.runner import JobRunner
    from app.repositories.background_job_repo import BackgroundJobRepository

    async with session_factory.begin() as db:
        repo = BackgroundJobRepository(db)
        await repo.enqueue('evaluation', {}, 'slow-evaluation', 'manual')
        await repo.enqueue('review_low_confidence', {}, 'new-question', 'scheduled')
    started, release = asyncio.Event(), asyncio.Event()
    async def slow(_):
        started.set()
        await release.wait()
    completed = []
    async def quick(_):
        completed.append('review')
    evaluation = JobRunner(session_factory, handlers={'evaluation': slow}, job_types=('evaluation',))
    foreground = JobRunner(session_factory, handlers={'review_low_confidence': quick},
                           job_types=('review_low_confidence', 'vectorize_pending'))
    task = asyncio.create_task(evaluation.run_once())
    try:
        await asyncio.wait_for(started.wait(), 2)
        assert await foreground.run_once()
        assert completed == ['review']
        assert not task.done()
    finally:
        release.set()
        await task


@pytest.mark.asyncio
async def test_review_scheduler_continues_with_next_batch_and_respects_source_backoff(session_factory):
    from app.jobs.runner import enqueue_maintenance_jobs

    now = datetime.utcnow()
    async with session_factory.begin() as session:
        first = LowConfidenceQuestion(raw_question='first', source='self_check')
        delayed = LowConfidenceQuestion(raw_question='later', source='self_check',
            processing_attempts=1, next_attempt_at=now + timedelta(minutes=2))
        exhausted = LowConfidenceQuestion(raw_question='failed', source='self_check',
            processing_status='failed', processing_attempts=5)
        session.add_all([first, delayed, exhausted])
    await enqueue_maintenance_jobs(session_factory, now)
    async with session_factory.begin() as session:
        job = await session.scalar(select(BackgroundJob).where(BackgroundJob.job_type=='review_low_confidence'))
        assert job is not None
        job.status = 'succeeded'
        source = await session.get(LowConfidenceQuestion, first.id)
        source.processing_status = 'done'
        # No more immediately eligible source. A completed source isn't replayed.
    await enqueue_maintenance_jobs(session_factory, now + timedelta(seconds=5))
    async with session_factory() as session:
        assert not (await session.scalars(select(BackgroundJob).where(
            BackgroundJob.job_type=='review_low_confidence', BackgroundJob.status=='queued'))).all()
    await enqueue_maintenance_jobs(session_factory, now + timedelta(minutes=3))
    async with session_factory() as session:
        jobs = list((await session.scalars(select(BackgroundJob).where(
            BackgroundJob.job_type=='review_low_confidence', BackgroundJob.status=='queued'))).all())
        assert len(jobs)==1
        assert str(delayed.id) in jobs[0].idempotency_key
