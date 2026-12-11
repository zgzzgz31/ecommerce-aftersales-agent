"""Operator-facing gates and durable topic-job commands."""

from sqlalchemy import select, text

from app.config import settings
from app.models.db_models import BackgroundJob
from app.repositories.topic_classification_repo import TopicClassificationRepository
from app.topics.client import TopicServiceError
from app.topics.jobs import (BATCH_TYPE, RECLASS_TYPE, _state,
                             enqueue_reclassify_all, enqueue_topic_batch, retry_topic_job)
from app.topics.taxonomy import load_taxonomy


async def approved_runtime(client, model_id: str) -> bool:
    if not settings.topic_classification_enabled or not model_id:
        return False
    try:
        health = await client.health()
    except TopicServiceError:
        return False
    taxonomy = load_taxonomy()
    return (health.get("ready") is True
            and health.get("production_ready") is True
            and health.get("artifact_status") == "approved_for_activation"
            and health.get("model_id") == model_id
            and health.get("taxonomy_version") == taxonomy.version
            and health.get("taxonomy_sha256") == taxonomy.sha256)


async def topic_status(session_factory, client) -> dict:
    async with session_factory.begin() as session:
        # SQLite's legacy driver does not begin a transaction for SELECT.
        # MySQL locks the same state row first as all model writers; its first
        # consistent read then belongs to this unchanged model version.
        if session.bind.dialect.name == "sqlite":
            await session.execute(text("BEGIN"))
        state = await _state(session, lock=True)
        model = dict(state.payload) if state is not None else None
        summary = await TopicClassificationRepository(session).summary()
        active = await session.scalar(select(BackgroundJob).where(
            BackgroundJob.job_type.in_((BATCH_TYPE, RECLASS_TYPE)),
            BackgroundJob.status.in_(("queued", "running")),
        ).order_by(BackgroundJob.created_at.desc(), BackgroundJob.id.desc()).limit(1))
        failed = await session.scalar(select(BackgroundJob).where(
            BackgroundJob.job_type.in_((BATCH_TYPE, RECLASS_TYPE)),
            BackgroundJob.status == "failed",
        ).order_by(BackgroundJob.updated_at.desc(), BackgroundJob.id.desc()).limit(1))
    return {
        **summary,
        "active_model_id": model.get("active_model_id") if model else None,
        "target_model_id": settings.topic_model_id or None,
        "enabled": settings.topic_classification_enabled,
        "service_ready": await approved_runtime(client, settings.topic_model_id),
        "active_job": ({"job_id": active.id, "job_type": active.job_type, "status": active.status}
                       if active else None),
        "latest_error": ({"job_id": failed.id, "error": failed.error_summary or "Topic job failed"}
                         if failed else None),
    }


async def queue_batch(session_factory, client, *, force: bool) -> int:
    if not await approved_runtime(client, settings.topic_model_id):
        raise TopicServiceError("Topic runtime is disabled, unavailable, or not approved for activation")
    job_id = await enqueue_topic_batch(session_factory, force=force)
    if job_id is None:
        raise TopicServiceError("No eligible topic batch is available to queue")
    return job_id


async def queue_retry(session_factory, client, *, parent_job_id: int) -> int:
    if type(parent_job_id) is not int or parent_job_id < 1:
        raise TopicServiceError("Topic retry requires a positive job ID")
    async with session_factory() as session:
        parent = await session.get(BackgroundJob, parent_job_id)
        if parent is None or parent.job_type not in (BATCH_TYPE, RECLASS_TYPE) or parent.status != "failed":
            raise TopicServiceError("TopicRetryParentInvalid")
        model_id = (parent.payload or {}).get("model_id")
    # Network health checks must run after releasing the inspection session.
    if model_id != settings.topic_model_id or not await approved_runtime(client, model_id):
        raise TopicServiceError("Target model is not configured, available, and approved for activation")
    job_id = await retry_topic_job(session_factory, parent_job_id)
    async with session_factory() as session:
        child = await session.get(BackgroundJob, job_id)
        if child is None or child.status not in ("queued", "running"):
            raise TopicServiceError("Retry child is terminal; inspect status and retry the failed child job ID explicitly")
    return job_id


async def queue_reclassification(session_factory, client, *, model_id: str) -> int:
    if model_id != settings.topic_model_id or not await approved_runtime(client, model_id):
        raise TopicServiceError("Target model is not configured, available, and approved for activation")
    job_id = await enqueue_reclassify_all(session_factory, model_id=model_id)
    if job_id is None:
        raise TopicServiceError("Target model is already active; no reclassification was queued")
    async with session_factory() as session:
        job = await session.get(BackgroundJob, job_id)
        if job is None or job.status not in ("queued", "running"):
            raise TopicServiceError("Previous reclassification is terminal; retry its failed job explicitly")
    return job_id
