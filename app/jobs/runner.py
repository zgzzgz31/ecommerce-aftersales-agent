"""Extensible, bounded polling runner for persistent background jobs."""

import asyncio
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, time, timedelta
import logging
from typing import Awaitable, Callable
from uuid import uuid4

from sqlalchemy import or_, select, update

from app.config import settings
from app.knowledge.review_normalization import ReviewNormalizationService
from app.knowledge.runtime_client import KnowledgeRuntimeClient
from app.knowledge.vectorization import PendingVectorizer
from app.models.db_models import BackgroundJob, KnowledgeChunk, LowConfidenceQuestion, ReviewQueue
from app.repositories.background_job_repo import BackgroundJobRepository
from app.repositories.review_queue_repo import ReviewQueueRepository


logger = logging.getLogger(__name__)
MAX_SOURCE_ATTEMPTS = 5
SOURCE_LEASE_SECONDS = 120


@dataclass(frozen=True)
class BatchResult:
    processed: int = 0
    failed: int = 0


class RetryableJobError(RuntimeError):
    """Handler completed with source rows that need a durable retry."""


def review_source_conditions(now: datetime):
    return (
        LowConfidenceQuestion.matched_review_id.is_(None),
        LowConfidenceQuestion.processing_attempts < MAX_SOURCE_ATTEMPTS,
        or_(
            LowConfidenceQuestion.processing_status.in_(["pending", "failed"]),
            (LowConfidenceQuestion.processing_status == "processing")
            & (LowConfidenceQuestion.processing_lease_until <= now),
        ),
        or_(LowConfidenceQuestion.next_attempt_at.is_(None), LowConfidenceQuestion.next_attempt_at <= now),
    )


async def process_low_confidence_batch(session_factory, normalizer, limit: int = 50) -> BatchResult:
    now = datetime.utcnow()
    async with session_factory.begin() as session:
        result = await session.scalars(
            select(LowConfidenceQuestion)
            .where(*review_source_conditions(now))
            .order_by(LowConfidenceQuestion.id)
            .limit(limit)
            .with_for_update(skip_locked=True)
        )
        rows = list(result)
        claimed_rows = []
        for row in rows:
            row.processing_status = "processing"
            row.processing_attempts += 1
            row.processing_lease_until = now + timedelta(seconds=SOURCE_LEASE_SECONDS)
            row.processing_error = None
            claimed_rows.append((row.id, row.processing_attempts))
    processed = failed = 0
    for row_id, claim_attempt in claimed_rows:
        async with session_factory() as session:
            row = await session.scalar(
                select(LowConfidenceQuestion).where(
                    LowConfidenceQuestion.id == row_id,
                    LowConfidenceQuestion.processing_status == "processing",
                    LowConfidenceQuestion.processing_attempts == claim_attempt,
                )
            )
            if row is None or row.matched_review_id is not None:
                continue
            raw_question = row.raw_question
            evidence = row.retrieved_chunks or []
            candidate_rows = await ReviewQueueRepository(session).candidates()
            candidates = [
                {"id": candidate.id, "normalized_question": candidate.normalized_question}
                for candidate in candidate_rows
            ]
        try:
            normalized = await normalizer.normalize(raw_question, evidence, candidates)
        except Exception as error:
            async with session_factory.begin() as session:
                current = await session.scalar(
                    select(LowConfidenceQuestion).where(
                        LowConfidenceQuestion.id == row_id,
                        LowConfidenceQuestion.matched_review_id.is_(None),
                        LowConfidenceQuestion.processing_status == "processing",
                        LowConfidenceQuestion.processing_attempts == claim_attempt,
                    ).with_for_update()
                )
                if current is not None:
                    current.processing_status = (
                        "failed" if current.processing_attempts >= MAX_SOURCE_ATTEMPTS else "pending"
                    )
                    current.processing_error = type(error).__name__[:120]
                    current.processing_lease_until = None
                    current.next_attempt_at = datetime.utcnow() + timedelta(
                        seconds=min(30 * (2 ** (current.processing_attempts - 1)), 3600)
                    )
            failed += 1
            continue

        try:
            async with session_factory.begin() as session:
                current = await session.scalar(
                    select(LowConfidenceQuestion).where(
                        LowConfidenceQuestion.id == row_id,
                        LowConfidenceQuestion.matched_review_id.is_(None),
                        LowConfidenceQuestion.processing_status == "processing",
                        LowConfidenceQuestion.processing_attempts == claim_attempt,
                    ).with_for_update()
                )
                if current is None:
                    continue
                review = await ReviewQueueRepository(session).upsert(
                    normalized.normalized_question,
                    normalized.suggested_answer,
                    normalized.duplicate_candidate_id,
                )
                current.matched_review_id = review.id
                current.processing_status = "done"
                current.processing_error = None
                current.processing_lease_until = None
                current.next_attempt_at = None
                processed += 1
                logger.info("flywheel_source_matched source_id=%s review_id=%s", row_id, review.id)
        except Exception as error:
            # Roll back the queue mutation and association together, then release
            # the earlier source-row lease so the next job can retry promptly.
            async with session_factory.begin() as session:
                current = await session.scalar(
                    select(LowConfidenceQuestion).where(
                        LowConfidenceQuestion.id == row_id,
                        LowConfidenceQuestion.matched_review_id.is_(None),
                        LowConfidenceQuestion.processing_status == "processing",
                        LowConfidenceQuestion.processing_attempts == claim_attempt,
                    ).with_for_update()
                )
                if current is not None:
                    current.processing_status = (
                        "failed" if current.processing_attempts >= MAX_SOURCE_ATTEMPTS else "pending"
                    )
                    current.processing_error = type(error).__name__[:120]
                    current.processing_lease_until = None
                    current.next_attempt_at = None
            raise
    return BatchResult(processed=processed, failed=failed)


JobHandler = Callable[[dict | None], Awaitable[object]]


class JobRunner:
    def __init__(self, session_factory, worker_id: str | None = None, handlers=None, job_types: tuple[str, ...] | None = None):
        self.session_factory = session_factory
        self.worker_id = worker_id or f"worker-{uuid4().hex}"
        self.handlers: dict[str, JobHandler] = handlers or {}
        self.job_types = job_types
        self._run_lock = asyncio.Lock()

    async def _heartbeat(self, job_id: int) -> None:
        while True:
            await asyncio.sleep(30)
            try:
                async with self.session_factory.begin() as session:
                    await session.execute(update(BackgroundJob).where(
                        BackgroundJob.id == job_id,
                        BackgroundJob.status == 'running',
                        BackgroundJob.lease_owner == self.worker_id,
                    ).values(lease_until=datetime.utcnow() + timedelta(seconds=120)))
            except Exception:
                logger.warning('background_job_heartbeat_failed job_id=%s', job_id)

    def register(self, job_type: str, handler: JobHandler) -> None:
        self.handlers[job_type] = handler

    async def run_once(self) -> bool:
        if self._run_lock.locked():
            return False
        async with self._run_lock:
            async with self.session_factory.begin() as session:
                job = await BackgroundJobRepository(session).claim_one(self.worker_id, datetime.utcnow(), self.job_types)
                if job is None:
                    return False
                job_id, job_type, payload = job.id, job.job_type, job.payload
                if job_type in ("topic_classify_batch", "topic_reclassify_all"):
                    payload = {**(payload or {}), "_job_id": job.id,
                               "_lease_owner": self.worker_id, "_attempts": job.attempts}
            heartbeat = asyncio.create_task(self._heartbeat(job_id))
            try:
                handler = self.handlers[job_type]
                result = await handler(payload)
                if isinstance(result, BatchResult) and result.failed:
                    raise RetryableJobError(f"{result.failed} source rows failed")
            except Exception as error:
                logger.warning("background_job_failed", extra={"job_type": job_type, "error_class": type(error).__name__})
                async with self.session_factory.begin() as session:
                    await BackgroundJobRepository(session).fail(job_id, self.worker_id, error, datetime.utcnow())
            else:
                async with self.session_factory.begin() as session:
                    await BackgroundJobRepository(session).succeed(job_id, self.worker_id, datetime.utcnow())
            finally:
                heartbeat.cancel()
                with suppress(asyncio.CancelledError):
                    await heartbeat
            return True


def create_job_runner(session_factory=None, normalizer=None, vectorizer=None, evaluation_service=None, *, job_types=None) -> JobRunner:
    from app.database import AsyncSessionLocal

    session_factory = session_factory or AsyncSessionLocal
    normalizer = normalizer or ReviewNormalizationService()
    runner = JobRunner(session_factory, job_types=job_types)
    runner.register(
        "review_low_confidence",
        lambda payload: process_low_confidence_batch(session_factory, normalizer, int((payload or {}).get("limit", 50))),
    )

    async def update_review_publication(payload, status: str, error: str | None = None) -> None:
        review_id = (payload or {}).get("review_id")
        if review_id is None:
            return
        async with session_factory.begin() as session:
            review = await session.get(ReviewQueue, review_id, with_for_update=True)
            if review is not None:
                review.publish_status = status
                review.publish_error = error

    async def review_chunk_is_done(payload) -> bool:
        chunk_id = (payload or {}).get("chunk_id")
        if chunk_id is None:
            return True
        async with session_factory() as session:
            chunk = await session.get(KnowledgeChunk, chunk_id)
            return chunk is not None and chunk.vectorize_status == "done"

    if vectorizer is None:
        async def run_vectorizer(_payload):
            async with KnowledgeRuntimeClient(
                settings.knowledge_runtime_url, settings.knowledge_runtime_timeout_seconds
            ) as runtime:
                return await PendingVectorizer(
                    session_factory, runtime, settings.knowledge_vectorize_batch_size
                ).run()

        async def vectorize_pending(payload):
            try:
                result = await run_vectorizer(payload)
            except Exception as error:
                status = "done" if await review_chunk_is_done(payload) else "failed"
                await update_review_publication(
                    payload, status, None if status == "done" else type(error).__name__[:120]
                )
                raise
            if await review_chunk_is_done(payload):
                await update_review_publication(payload, "done")
            return result

        runner.register("vectorize_pending", vectorize_pending)
    else:
        async def vectorize_pending(payload):
            try:
                result = await vectorizer.run()
            except Exception as error:
                status = "done" if await review_chunk_is_done(payload) else "failed"
                await update_review_publication(
                    payload, status, None if status == "done" else type(error).__name__[:120]
                )
                raise
            if await review_chunk_is_done(payload):
                await update_review_publication(payload, "done")
            return result

        runner.register("vectorize_pending", vectorize_pending)

    if evaluation_service is None:
        from app.services.evaluation_job_service import EvaluationJobService

        evaluation_service = EvaluationJobService(session_factory)
    runner.register("evaluation", evaluation_service.run)
    return runner


def create_topic_job_runner(session_factory, client, *, job_types=None, stage_dir=None) -> JobRunner:
    from app.topics.jobs import BATCH_TYPE, RECLASS_TYPE, classify_topic_batch, reclassify_all_topics

    runner = JobRunner(session_factory, job_types=job_types or (BATCH_TYPE, RECLASS_TYPE))
    runner.register(BATCH_TYPE, lambda payload: classify_topic_batch(session_factory, client, payload))
    async def reclassify(payload):
        kwargs = {"model_id": payload["model_id"], "job_payload": payload}
        if stage_dir is not None:
            kwargs["stage_dir"] = stage_dir
        return await reclassify_all_topics(session_factory, client, **kwargs)
    runner.register(RECLASS_TYPE, reclassify)
    return runner


async def run_topic_worker_once(session_factory, client, runner: JobRunner | None = None) -> bool:
    """Schedule and run one ready batch; return false for idle or candidate runtimes."""
    if not settings.topic_classification_enabled:
        return False
    from app.topics.jobs import BATCH_TYPE, RECLASS_TYPE, enqueue_topic_batch
    from app.topics.taxonomy import load_taxonomy

    await enqueue_topic_batch(session_factory)
    async with session_factory() as session:
        switching = await session.scalar(select(BackgroundJob).where(
            BackgroundJob.job_type == RECLASS_TYPE,
            BackgroundJob.status.in_(("queued", "running")),
        ).limit(1))
        available = switching or await session.scalar(select(BackgroundJob).where(
            BackgroundJob.job_type == BATCH_TYPE,
            BackgroundJob.status.in_(("queued", "running")),
        ).limit(1))
    if available is None:
        return False
    selected_type = RECLASS_TYPE if switching is not None else BATCH_TYPE
    if selected_type == BATCH_TYPE and available.payload.get("model_id") != settings.topic_model_id:
        return False
    health = await client.health()
    taxonomy = load_taxonomy()
    if not (health.get("ready") is True
            and health.get("production_ready") is True
            and health.get("artifact_status") == "approved_for_activation"
            and health.get("model_id") == available.payload.get("model_id")
            and health.get("taxonomy_version") == taxonomy.version
            and health.get("taxonomy_sha256") == taxonomy.sha256):
        return False
    selected_runner = (runner if runner is not None and runner.job_types == (selected_type,)
                       else create_topic_job_runner(session_factory, client, job_types=(selected_type,)))
    return await selected_runner.run_once()


async def enqueue_maintenance_jobs(
    session_factory, now: datetime | None = None, *, include_evaluation: bool = False
) -> None:
    now = now or datetime.utcnow()
    # ``now`` is UTC in the worker. Convert it before deriving the stable
    # daily key so a local calendar day is never split across two jobs.
    from zoneinfo import ZoneInfo

    local_now = (
        now.replace(tzinfo=ZoneInfo("UTC"))
        if now.tzinfo is None
        else now.astimezone(ZoneInfo("UTC"))
    ).astimezone(ZoneInfo(settings.evaluation_timezone))
    due_date = now.date().isoformat()
    async with session_factory.begin() as session:
        repo = BackgroundJobRepository(session)
        active_review = await session.scalar(select(BackgroundJob.id).where(
            BackgroundJob.job_type == "review_low_confidence",
            BackgroundJob.status.in_(["queued", "running"]),
            BackgroundJob.attempts < repo.max_attempts,
        ).limit(1))
        if active_review is None:
            source = await session.scalar(select(LowConfidenceQuestion).where(
                *review_source_conditions(now),
            ).order_by(LowConfidenceQuestion.id).limit(1))
            if source is not None:
                # Per-source/attempt fencing lets fresh work run on the same
                # day without spawning a job on every empty poll. Source-row
                # leases and matched_review_id still make processing idempotent.
                await repo.enqueue("review_low_confidence", {"limit": 50},
                    f"review:source:{source.id}:attempt:{source.processing_attempts}", "scheduled")
        await repo.enqueue("vectorize_pending", {}, f"vectorize:{due_date}", "scheduled")
        schedule_at = time(
            hour=max(0, min(23, settings.evaluation_schedule_hour)),
            minute=max(0, min(59, settings.evaluation_schedule_minute)),
        )
        if include_evaluation and local_now.time().replace(second=0, microsecond=0) >= schedule_at:
            evaluation_date = local_now.date().isoformat()
            await repo.enqueue(
                "evaluation",
                {"triggered_by": "定时", "local_date": evaluation_date},
                f"evaluation:{evaluation_date}",
                "scheduled",
            )


async def run_worker(poll_seconds: float = 2.0) -> None:
    from app.database import AsyncSessionLocal

    async def lane(job_types, maintenance=False):
        runner = create_job_runner(AsyncSessionLocal, job_types=job_types)
        while True:
            try:
                if maintenance:
                    await enqueue_maintenance_jobs(AsyncSessionLocal, include_evaluation=True)
                if not await runner.run_once():
                    await asyncio.sleep(max(0.25, min(poll_seconds, 30.0)))
            except asyncio.CancelledError:
                raise
            except Exception as error:
                logger.error("worker_poll_failed", extra={"error_class": type(error).__name__})
                await asyncio.sleep(max(1.0, min(poll_seconds, 30.0)))

    async def topic_lane():
        from app.topics.client import TopicClient

        client = TopicClient(settings.topic_runtime_url, settings.topic_runtime_timeout_seconds)
        backoff = 30.0
        while True:
            try:
                processed = await run_topic_worker_once(AsyncSessionLocal, client)
                backoff = 30.0
                if not processed:
                    await asyncio.sleep(30.0)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                logger.warning("topic_worker_unavailable", extra={"error_class": type(error).__name__})
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 300.0)

    # Evaluation can take minutes. Give pool normalization/publication its own
    # lane so a whole evaluation round never blocks a user's new question.
    async with asyncio.TaskGroup() as group:
        group.create_task(lane(('review_low_confidence', 'vectorize_pending'), maintenance=True))
        group.create_task(lane(('evaluation',)))
        if settings.topic_classification_enabled:
            group.create_task(topic_lane())
