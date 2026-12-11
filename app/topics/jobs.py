"""Persistent topic batches and atomic model-version activation."""

import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError
from sqlalchemy import delete, func, select

from app.config import settings
from app.knowledge.privacy import redact_pii
from app.models.db_models import BackgroundJob, LowConfidenceQuestion, TopicClassification
from app.repositories.background_job_repo import BackgroundJobRepository
from app.repositories.topic_classification_repo import TopicClassificationRepository
from app.topics.client import TopicServiceError
from app.topics.schemas import TopicClassificationResponse
from app.topics.taxonomy import load_taxonomy


STATE_KEY = "topics:active-model"
BATCH_TYPE = "topic_classify_batch"
RECLASS_TYPE = "topic_reclassify_all"
SKIP_TYPE = "topic_skip"


def _raw_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _batch_key(model_id: str, ids: list[int]) -> str:
    digest = hashlib.sha256(",".join(str(item) for item in ids).encode("ascii")).hexdigest()
    return f"topics:{model_id}:{digest}"


def _skip_key(model_id: str, question_id: int, raw_hash: str) -> str:
    return f"topics:skip:{model_id}:{question_id}:{raw_hash}"


def _identity(payload: dict) -> tuple[str, str]:
    taxonomy = load_taxonomy()
    model_id = payload.get("model_id")
    taxonomy_hash = payload.get("taxonomy_sha256")
    if not isinstance(model_id, str) or not model_id or taxonomy_hash != taxonomy.sha256:
        raise TopicServiceError("TopicModelIdentityInvalid")
    return model_id, taxonomy_hash


async def _state(session, *, lock: bool = False) -> BackgroundJob | None:
    query = select(BackgroundJob).where(
        BackgroundJob.job_type == "topic_model_state",
        BackgroundJob.idempotency_key == STATE_KEY,
    )
    return await session.scalar(query.with_for_update() if lock else query)


async def active_topic_model(session_factory) -> dict | None:
    """Return the version that owns persisted statistics, never runtime health."""
    async with session_factory() as session:
        state = await _state(session)
        return dict(state.payload) if state is not None else None


async def _ensure_state(session, model_id: str, taxonomy_hash: str) -> BackgroundJob:
    state = await _state(session, lock=True)
    if state is None:
        existing = await session.scalar(select(func.count()).select_from(TopicClassification))
        if existing:
            raise TopicServiceError("LegacyTopicResultsRequireReclassification")
        state = await BackgroundJobRepository(session).enqueue(
            "topic_model_state", {"active_model_id": model_id, "taxonomy_hash": taxonomy_hash},
            STATE_KEY, "system",
        )
        state.status = "succeeded"
        state.completed_at = datetime.utcnow()
        await session.flush()
    if state.status != "succeeded" or state.payload != {
        "active_model_id": model_id, "taxonomy_hash": taxonomy_hash
    }:
        raise TopicServiceError("ActiveTopicModelMismatch")
    return state


async def enqueue_topic_batch(session_factory, *, force: bool = False) -> int | None:
    model_id = settings.topic_model_id
    if not model_id:
        return None
    taxonomy_hash = load_taxonomy().sha256
    async with session_factory.begin() as session:
        await _state(session, lock=True)
        switching = await session.scalar(select(BackgroundJob.id).where(
            BackgroundJob.job_type == RECLASS_TYPE,
            BackgroundJob.status.in_(("queued", "running")),
        ).limit(1))
        if switching is not None:
            return None
        await _ensure_state(session, model_id, taxonomy_hash)
        active = await session.scalar(select(BackgroundJob.id).where(
            BackgroundJob.job_type == BATCH_TYPE,
            BackgroundJob.status.in_(("queued", "running")),
        ).limit(1))
        if active is not None:
            return None
        skip_keys = set((await session.scalars(select(BackgroundJob.idempotency_key).where(
            BackgroundJob.job_type == SKIP_TYPE,
        ))).all())
        rows = (await session.scalars(
            select(LowConfidenceQuestion)
            .outerjoin(TopicClassification, TopicClassification.question_id == LowConfidenceQuestion.id)
            .where(TopicClassification.id.is_(None))
            .order_by(LowConfidenceQuestion.id)
        )).all()
        eligible = [row.id for row in rows if _skip_key(model_id, row.id, _raw_hash(row.raw_question)) not in skip_keys]
        ids = eligible[:settings.topic_classification_batch_size]
        if len(ids) < (1 if force else settings.topic_classification_min_batch):
            return None
        key = _batch_key(model_id, ids)
        existing = await session.scalar(select(BackgroundJob).where(BackgroundJob.idempotency_key == key))
        if existing is not None:
            if existing.status != "succeeded":
                return None
            previous_hashes = existing.payload.get("raw_hashes", {})
            selected_hashes = {str(row.id): _raw_hash(row.raw_question) for row in rows if row.id in ids}
            if previous_hashes == selected_hashes:
                return None
            parent_job_id = existing.id
            source_digest = _raw_hash(json.dumps(selected_hashes, sort_keys=True))
            key = f"{key}:source:{source_digest}"
            linked = await session.scalar(select(BackgroundJob).where(BackgroundJob.idempotency_key == key))
            if linked is not None:
                return None
        else:
            selected_hashes = {str(row.id): _raw_hash(row.raw_question) for row in rows if row.id in ids}
            parent_job_id = None
        payload = {"question_ids": ids, "model_id": model_id,
                   "taxonomy_sha256": taxonomy_hash, "force": force,
                   "raw_hashes": selected_hashes}
        if parent_job_id is not None:
            payload["parent_job_id"] = parent_job_id
        row = await BackgroundJobRepository(session).enqueue(
            BATCH_TYPE,
            payload,
            key, "manual" if force else "scheduled",
        )
        return row.id if row.status == "queued" else None


async def enqueue_reclassify_all(session_factory, *, model_id: str) -> int | None:
    """Queue one explicit whole-pool model switch with its base version fenced."""
    if not model_id:
        raise TopicServiceError("TopicModelIdentityInvalid")
    taxonomy_hash = load_taxonomy().sha256
    async with session_factory.begin() as session:
        state = await _state(session, lock=True)
        if state is None:
            state = await BackgroundJobRepository(session).enqueue(
                "topic_model_state", {"active_model_id": None, "taxonomy_hash": None},
                STATE_KEY, "system",
            )
            state.status = "succeeded"
            state.completed_at = datetime.utcnow()
            await session.flush()
        if state is not None and state.payload == {
            "active_model_id": model_id, "taxonomy_hash": taxonomy_hash
        }:
            return None
        active = await session.scalar(select(BackgroundJob).where(
            BackgroundJob.job_type == RECLASS_TYPE,
            BackgroundJob.status.in_(("queued", "running")),
        ).limit(1))
        if active is not None:
            if active.payload.get("model_id") != model_id:
                raise TopicServiceError("TopicReclassificationAlreadyActive")
            return active.id
        base = dict(state.payload) if state is not None else None
        key = f"topics:reclassify:{model_id}:{_raw_hash(json.dumps(base, sort_keys=True))}"
        job = await BackgroundJobRepository(session).enqueue(
            RECLASS_TYPE,
            {"model_id": model_id, "taxonomy_sha256": taxonomy_hash, "base_state": base},
            key, "manual",
        )
        return job.id


async def retry_topic_job(session_factory, parent_job_id: int) -> int:
    """Explicit linked attempt for a terminal batch or whole-pool switch."""
    async with session_factory.begin() as session:
        state = await _state(session, lock=True)
        parent = await session.get(BackgroundJob, parent_job_id, with_for_update=True)
        if parent is None or parent.job_type not in (BATCH_TYPE, RECLASS_TYPE) or parent.status != "failed":
            raise TopicServiceError("TopicRetryParentInvalid")
        payload = dict(parent.payload)
        if parent.job_type == BATCH_TYPE:
            switching = await session.scalar(select(BackgroundJob.id).where(
                BackgroundJob.job_type == RECLASS_TYPE,
                BackgroundJob.status.in_(("queued", "running")),
            ).limit(1))
            if switching is not None:
                raise TopicServiceError("TopicReclassificationActive")
            model_id, taxonomy_hash = _identity(payload)
            if (state is None or state.payload != {
                    "active_model_id": model_id, "taxonomy_hash": taxonomy_hash}):
                raise TopicServiceError("ActiveTopicModelMismatch")
        else:
            if payload.get("base_state") != (dict(state.payload) if state is not None else None):
                raise TopicServiceError("BaseTopicModelChanged")
            child = await session.scalar(select(BackgroundJob).where(
                BackgroundJob.idempotency_key == f"topics:retry:{parent_job_id}"
            ))
            if child is not None:
                return child.id
            active = await session.scalar(select(BackgroundJob.id).where(
                BackgroundJob.job_type == RECLASS_TYPE,
                BackgroundJob.status.in_(("queued", "running")),
            ).limit(1))
            if active is not None:
                raise TopicServiceError("BaseTopicModelChanged")
        payload["parent_job_id"] = parent_job_id
        key = f"topics:retry:{parent_job_id}"
        return (await BackgroundJobRepository(session).enqueue(parent.job_type, payload, key, "manual")).id


async def retry_topic_batch(session_factory, parent_job_id: int) -> int:
    return await retry_topic_job(session_factory, parent_job_id)


def _prepared(row) -> dict:
    redacted = redact_pii(row.raw_question).strip()
    reason = None
    if not redacted:
        reason = "empty_redacted"
    elif len(redacted) > 2048:
        reason = "input_too_long"
    return {"question_id": row.id, "raw_hash": _raw_hash(row.raw_question),
            "text": redacted if reason is None else None, "skip": reason}


def _validated_predictions(response: dict, ids: list[int], model_id: str) -> list[dict]:
    try:
        parsed = TopicClassificationResponse.model_validate(response)
    except (ValidationError, TypeError):
        raise TopicServiceError("InvalidTopicResponse") from None
    if parsed.model_id != model_id or [item.question_id for item in parsed.items] != ids:
        raise TopicServiceError("TopicResponseIdentityMismatch")
    return [item.model_dump() for item in parsed.items]


async def _infer(client, prepared: list[dict], model_id: str) -> tuple[list[dict], list[dict]]:
    inputs = [{"question_id": row["question_id"], "text": row["text"]}
              for row in prepared if row["skip"] is None]
    predictions = []
    if inputs:
        response = await client.classify(inputs, expected_model_id=model_id)
        predictions = _validated_predictions(response, [item["question_id"] for item in inputs], model_id)
    by_id = {row["question_id"]: row for row in predictions}
    usable, skipped = [], []
    for row in prepared:
        prediction = by_id.get(row["question_id"])
        if row["skip"] or (prediction is not None and prediction["truncated"]):
            skipped.append({"question_id": row["question_id"], "raw_hash": row["raw_hash"],
                            "reason": row["skip"] or "truncated"})
        elif prediction is not None:
            usable.append({"question_id": row["question_id"], "raw_hash": row["raw_hash"],
                           "labels": prediction["labels"]})
    return usable, skipped


async def _owned_job(session, payload: dict) -> BackgroundJob | None:
    job_id = payload.get("_job_id")
    if job_id is None:
        return
    job = await session.scalar(select(BackgroundJob).where(
        BackgroundJob.id == job_id, BackgroundJob.status == "running",
        BackgroundJob.lease_owner == payload.get("_lease_owner"),
        BackgroundJob.attempts == payload.get("_attempts"),
        BackgroundJob.lease_until > datetime.utcnow(),
    ).with_for_update())
    if job is None:
        raise TopicServiceError("TopicJobLeaseLost")
    return job


async def _record_skips(session, model_id: str, skipped: list[dict]) -> None:
    repo = BackgroundJobRepository(session)
    for row in skipped:
        marker = await repo.enqueue(
            SKIP_TYPE, {"question_id": row["question_id"], "raw_hash": row["raw_hash"],
                        "model_id": model_id, "reason": row["reason"]},
            _skip_key(model_id, row["question_id"], row["raw_hash"]), "system",
        )
        marker.status = "succeeded"
        marker.completed_at = datetime.utcnow()


async def classify_topic_batch(session_factory, client, payload: dict) -> dict:
    model_id, taxonomy_hash = _identity(payload)
    ids = payload.get("question_ids")
    if (not isinstance(ids, list) or not ids or len(ids) > 32
            or any(type(item) is not int or item < 1 for item in ids)
            or ids != sorted(set(ids))):
        raise TopicServiceError("TopicBatchIdsInvalid")
    async with session_factory() as session:
        rows = (await session.scalars(select(LowConfidenceQuestion).where(
            LowConfidenceQuestion.id.in_(ids)).order_by(LowConfidenceQuestion.id)
        )).all()
        prepared = [_prepared(row) for row in rows]
    usable, skipped = await _infer(client, prepared, model_id)
    async with session_factory.begin() as session:
        await _ensure_state(session, model_id, taxonomy_hash)
        await _owned_job(session, payload)
        current = (await session.scalars(select(LowConfidenceQuestion).where(
            LowConfidenceQuestion.id.in_(ids)).order_by(LowConfidenceQuestion.id).with_for_update()
        )).all()
        current_hashes = {row.id: _raw_hash(row.raw_question) for row in current}
        valid = [row for row in usable if current_hashes.get(row["question_id"]) == row["raw_hash"]]
        valid_skips = [row for row in skipped if current_hashes.get(row["question_id"]) == row["raw_hash"]]
        saved = await TopicClassificationRepository(session).save_batch(valid)
        await _record_skips(session, model_id, valid_skips)
    return {"classified": saved, "skipped": len(valid_skips),
            "stale_or_deleted": len(ids) - len(valid) - len(valid_skips)}


async def reclassify_all_topics(session_factory, client, *, model_id: str,
                                stage_dir: str | Path = ".data/ch10/reclassify",
                                job_payload: dict | None = None) -> dict:
    taxonomy_hash = load_taxonomy().sha256
    if not model_id:
        raise TopicServiceError("TopicModelIdentityInvalid")
    async with session_factory() as session:
        state = await _state(session)
        base_state = dict(state.payload) if state is not None else None
        if job_payload is not None and (job_payload.get("base_state") != base_state
                                        or job_payload.get("taxonomy_sha256") != taxonomy_hash):
            raise TopicServiceError("BaseTopicModelChanged")
        rows = (await session.scalars(select(LowConfidenceQuestion).order_by(LowConfidenceQuestion.id))).all()
        prepared = [_prepared(row) for row in rows]
    stage_path = Path(stage_dir) / f"{uuid4().hex}.jsonl"
    stage_path.parent.mkdir(parents=True, exist_ok=True)
    staged = []
    try:
        with stage_path.open("w", encoding="utf-8") as output:
            for start in range(0, len(prepared), settings.topic_classification_batch_size):
                batch = prepared[start:start + settings.topic_classification_batch_size]
                usable, skipped = await _infer(client, batch, model_id)
                records = [{**row, "model_id": model_id, "taxonomy_sha256": taxonomy_hash}
                           for row in usable + skipped]
                staged.extend(records)
                for record in records:
                    output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            os.fsync(output.fileno())
    except Exception:
        raise
    async with session_factory.begin() as session:
        state = await _state(session, lock=True)
        if (dict(state.payload) if state is not None else None) != base_state:
            raise TopicServiceError("BaseTopicModelChanged")
        owned_job = await _owned_job(session, job_payload) if job_payload is not None else None
        if state is None:
            state = BackgroundJob(job_type="topic_model_state", idempotency_key=STATE_KEY,
                                  status="succeeded", trigger_source="system",
                                  available_at=datetime.utcnow(), payload={})
            session.add(state)
            await session.flush()
        old_jobs = (await session.scalars(select(BackgroundJob).where(
            BackgroundJob.job_type == BATCH_TYPE,
            BackgroundJob.status.in_(("queued", "running")),
        ).order_by(BackgroundJob.id).with_for_update())).all()
        for old in old_jobs:
            old.status = "failed"
            old.completed_at = datetime.utcnow()
            old.lease_owner = None
            old.lease_until = None
            old.error_summary = "TopicModelSuperseded"
        current = (await session.scalars(select(LowConfidenceQuestion).order_by(
            LowConfidenceQuestion.id).with_for_update()
        )).all()
        hashes = {row.id: _raw_hash(row.raw_question) for row in current}
        await session.execute(delete(TopicClassification))
        valid = [row for row in staged if row.get("labels") is not None
                 and hashes.get(row["question_id"]) == row["raw_hash"]]
        skipped = [row for row in staged if row.get("reason") is not None
                   and hashes.get(row["question_id"]) == row["raw_hash"]]
        saved = await TopicClassificationRepository(session).save_batch(valid, replace_existing=True)
        await _record_skips(session, model_id, skipped)
        state.payload = {"active_model_id": model_id, "taxonomy_hash": taxonomy_hash}
        if owned_job is not None:
            # The leased operation and its outcome have one commit boundary.
            # JobRunner's normal completion becomes a harmless no-op afterward.
            owned_job.status = "succeeded"
            owned_job.completed_at = datetime.utcnow()
            owned_job.lease_owner = None
            owned_job.lease_until = None
            owned_job.error_summary = None
    return {"classified": saved, "skipped": len(skipped), "stale_or_new": len(hashes) - saved - len(skipped),
            "stage_path": str(stage_path)}
