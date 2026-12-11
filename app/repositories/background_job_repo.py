"""Persistent background job enqueueing, leasing, and retry state."""

from datetime import datetime, timedelta

from sqlalchemy import and_, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import BackgroundJob


class BackgroundJobRepository:
    def __init__(self, session: AsyncSession, max_attempts: int = 5, lease_seconds: int = 120):
        self.session = session
        self.max_attempts = max_attempts
        self.lease_seconds = lease_seconds

    async def enqueue(
        self, job_type: str, payload: dict | None, idempotency_key: str | None, trigger: str
    ) -> BackgroundJob:
        if idempotency_key is not None:
            existing = await self.session.scalar(
                select(BackgroundJob).where(BackgroundJob.idempotency_key == idempotency_key)
            )
            if existing is not None:
                return existing
        row = BackgroundJob(
            job_type=job_type,
            payload=payload,
            trigger_source=trigger,
            idempotency_key=idempotency_key,
            available_at=datetime.utcnow(),
        )
        try:
            async with self.session.begin_nested():
                self.session.add(row)
                await self.session.flush()
        except IntegrityError:
            if idempotency_key is None:
                raise
            existing = await self.session.scalar(
                select(BackgroundJob)
                .where(BackgroundJob.idempotency_key == idempotency_key)
                .with_for_update()
            )
            if existing is None:
                raise
            return existing
        return row

    async def claim_one(self, worker_id: str, now: datetime, job_types: tuple[str, ...] | None = None) -> BackgroundJob | None:
        await self.session.execute(
            update(BackgroundJob)
            .where(
                BackgroundJob.status == "running",
                BackgroundJob.lease_until <= now,
                BackgroundJob.attempts >= self.max_attempts,
            )
            .values(
                status="failed",
                lease_owner=None,
                lease_until=None,
                completed_at=now,
                error_summary="WorkerLeaseExpired",
            )
        )
        available = or_(
            and_(BackgroundJob.status == "queued", BackgroundJob.available_at <= now),
            and_(BackgroundJob.status == "running", BackgroundJob.lease_until <= now),
        )
        if job_types is not None:
            available = and_(available, BackgroundJob.job_type.in_(job_types))
        # SQLite ignores FOR UPDATE/SKIP LOCKED. Select a candidate, then claim
        # it with a conditional UPDATE: the database write lock makes only one
        # concurrent claimant win on SQLite, while MySQL gets the same fencing
        # behavior without relying on a dialect-specific locking clause.
        for _ in range(3):
            candidate_id = await self.session.scalar(
                select(BackgroundJob.id)
                .where(available, BackgroundJob.attempts < self.max_attempts)
                .order_by(BackgroundJob.available_at, BackgroundJob.id)
                .limit(1)
            )
            if candidate_id is None:
                return None
            result = await self.session.execute(
                update(BackgroundJob)
                .where(BackgroundJob.id == candidate_id, available, BackgroundJob.attempts < self.max_attempts)
                .values(
                    status="running",
                    attempts=BackgroundJob.attempts + 1,
                    lease_owner=worker_id,
                    lease_until=now + timedelta(seconds=self.lease_seconds),
                    started_at=func.coalesce(BackgroundJob.started_at, now),
                    error_summary=None,
                )
            )
            if result.rowcount:
                return await self.session.get(BackgroundJob, candidate_id)
        return None

    async def succeed(self, job_id: int, worker_id: str, now: datetime) -> bool:
        row = await self._owned_job(job_id, worker_id)
        if row is None:
            return False
        row.status = "succeeded"
        row.completed_at = now
        row.lease_owner = None
        row.lease_until = None
        row.error_summary = None
        return True

    async def fail(
        self, job_id: int, worker_id: str, error: Exception, now: datetime
    ) -> bool:
        row = await self._owned_job(job_id, worker_id)
        if row is None:
            return False
        row.error_summary = type(error).__name__[:120]
        row.lease_owner = None
        row.lease_until = None
        if row.attempts >= self.max_attempts:
            row.status = "failed"
            row.completed_at = now
        else:
            row.status = "queued"
            row.available_at = now + timedelta(seconds=min(30 * (2 ** (row.attempts - 1)), 3600))
        return True

    async def _owned_job(self, job_id: int, worker_id: str) -> BackgroundJob | None:
        return await self.session.scalar(
            select(BackgroundJob)
            .where(
                BackgroundJob.id == job_id,
                BackgroundJob.status == "running",
                BackgroundJob.lease_owner == worker_id,
            )
            .with_for_update()
        )
