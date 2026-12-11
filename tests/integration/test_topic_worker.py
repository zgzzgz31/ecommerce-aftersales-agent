import hashlib
import asyncio

import httpx
import pytest
import pytest_asyncio
from sqlalchemy import event, func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.config import settings
from app.database import Base
from app.models.db_models import BackgroundJob, LowConfidenceQuestion, TopicClassification
from app.topics.client import TopicServiceError
from app.topics.jobs import (classify_topic_batch, enqueue_topic_batch,
                             enqueue_reclassify_all, reclassify_all_topics)
from app.topics.taxonomy import load_taxonomy


@pytest_asyncio.fixture
async def factory(tmp_path, monkeypatch):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'topics.db'}")
    @event.listens_for(engine.sync_engine, "connect")
    def foreign_keys(connection, _):
        connection.execute("PRAGMA foreign_keys=ON")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    monkeypatch.setattr(settings, "topic_model_id", "model-test")
    monkeypatch.setattr(settings, "topic_classification_min_batch", 16)
    monkeypatch.setattr(settings, "topic_classification_batch_size", 32)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


class FakeClient:
    async def classify(self, items, *, expected_model_id):
        taxonomy = load_taxonomy()
        return {"model_id": expected_model_id, "taxonomy_version": taxonomy.version,
                "items": [{"question_id": item["question_id"], "labels": [taxonomy.labels[0]],
                           "scores": {label: 0.5 for label in taxonomy.labels}, "truncated": False}
                          for item in items]}


class BrokenClient:
    async def classify(self, items, *, expected_model_id):
        raise TopicServiceError("HTTPStatusError")


async def seed_pool_questions(factory, count):
    async with factory.begin() as db:
        rows = [LowConfidenceQuestion(raw_question=f"question {i}", source="self_check") for i in range(count)]
        db.add_all(rows)
        await db.flush()
        return [row.id for row in rows]


async def job_payload(factory, job_id):
    async with factory() as db:
        return (await db.get(BackgroundJob, job_id)).payload


async def seeded_topic_payload(factory, client, count):
    ids = await seed_pool_questions(factory, count)
    return {"question_ids": ids, "model_id": "model-test",
            "taxonomy_sha256": load_taxonomy().sha256, "force": False}


async def classification_count(factory):
    async with factory() as db:
        return await db.scalar(select(func.count()).select_from(TopicClassification))


async def delete_source_question(factory, question_id):
    async with factory.begin() as db:
        await db.delete(await db.get(LowConfidenceQuestion, question_id))


async def source_exists(factory, question_id):
    async with factory() as db:
        return await db.get(LowConfidenceQuestion, question_id) is not None


@pytest.mark.asyncio
async def test_minimum_force_and_stable_batch(factory):
    await seed_pool_questions(factory, 15)
    assert await enqueue_topic_batch(factory) is None
    forced = await enqueue_topic_batch(factory, force=True)
    assert forced is not None
    assert await enqueue_topic_batch(factory, force=True) is None
    payload = await job_payload(factory, forced)
    assert len(payload["question_ids"]) == 15
    assert payload["question_ids"] == sorted(payload["question_ids"])
    async with factory() as db:
        job = await db.get(BackgroundJob, forced)
        digest = hashlib.sha256(",".join(map(str, payload["question_ids"])).encode()).hexdigest()
        assert job.idempotency_key == f"topics:model-test:{digest}"


@pytest.mark.asyncio
async def test_batch_failure_has_no_partial_labels(factory):
    await seed_pool_questions(factory, count=16)
    job_id = await enqueue_topic_batch(factory)
    assert job_id is not None
    with pytest.raises(TopicServiceError):
        await classify_topic_batch(factory, BrokenClient(), await job_payload(factory, job_id))
    assert await classification_count(factory) == 0


@pytest.mark.asyncio
async def test_repeated_batch_and_deleted_parent_do_not_resurrect_questions(factory):
    payload = await seeded_topic_payload(factory, FakeClient(), count=16)
    await delete_source_question(factory, payload["question_ids"][0])
    await classify_topic_batch(factory, FakeClient(), payload)
    await classify_topic_batch(factory, FakeClient(), payload)
    assert await classification_count(factory) == 15
    assert not await source_exists(factory, payload["question_ids"][0])


@pytest.mark.asyncio
async def test_wrong_model_cannot_mix_with_active_version(factory):
    payload = await seeded_topic_payload(factory, FakeClient(), count=16)
    await classify_topic_batch(factory, FakeClient(), payload)
    payload["model_id"] = "model-next"
    with pytest.raises(TopicServiceError):
        await classify_topic_batch(factory, FakeClient(), payload)
    assert await classification_count(factory) == 16


@pytest.mark.asyncio
async def test_reclassification_failure_preserves_old_rows_and_version(factory, tmp_path):
    payload = await seeded_topic_payload(factory, FakeClient(), count=16)
    await classify_topic_batch(factory, FakeClient(), payload)
    with pytest.raises(TopicServiceError):
        await reclassify_all_topics(factory, BrokenClient(), model_id="model-next", stage_dir=tmp_path)
    async with factory() as db:
        state = await db.scalar(select(BackgroundJob).where(BackgroundJob.idempotency_key == "topics:active-model"))
        assert state.payload["active_model_id"] == "model-test"
    assert await classification_count(factory) == 16


@pytest.mark.asyncio
async def test_runner_failure_retries_without_writing_labels(factory):
    from app.jobs.runner import create_topic_job_runner
    await seed_pool_questions(factory, 16)
    job_id = await enqueue_topic_batch(factory)
    runner = create_topic_job_runner(factory, BrokenClient())
    assert await runner.run_once()
    async with factory() as db:
        job = await db.get(BackgroundJob, job_id)
        assert job.status == "queued"
        assert job.attempts == 1
        assert job.error_summary == "TopicServiceError"
    assert await classification_count(factory) == 0


@pytest.mark.asyncio
async def test_candidate_health_blocks_automatic_claim(factory, monkeypatch):
    from app.jobs.runner import run_topic_worker_once
    monkeypatch.setattr(settings, "topic_classification_enabled", True)
    await seed_pool_questions(factory, 16)
    class Candidate(FakeClient):
        async def health(self):
            taxonomy = load_taxonomy()
            return {"ready": True, "production_ready": False, "model_id": "model-test",
                    "taxonomy_version": taxonomy.version, "taxonomy_sha256": taxonomy.sha256,
                    "artifact_status": "human_reviewed_candidate"}
    assert not await run_topic_worker_once(factory, Candidate())
    async with factory() as db:
        job = await db.scalar(select(BackgroundJob).where(BackgroundJob.job_type == "topic_classify_batch"))
        assert job.status == "queued"
        assert job.attempts == 0
    assert await classification_count(factory) == 0


@pytest.mark.asyncio
async def test_reclassification_switches_all_rows_and_skips_changed_source(factory, tmp_path):
    payload = await seeded_topic_payload(factory, FakeClient(), count=16)
    await classify_topic_batch(factory, FakeClient(), payload)
    class ChangedClient(FakeClient):
        async def classify(self, items, *, expected_model_id):
            async with factory.begin() as db:
                source = await db.get(LowConfidenceQuestion, payload["question_ids"][0])
                source.raw_question = "changed during inference"
            result = await super().classify(items, expected_model_id=expected_model_id)
            for row in result["items"]:
                row["labels"] = [load_taxonomy().labels[1]]
            return result
    outcome = await reclassify_all_topics(factory, ChangedClient(), model_id="model-next", stage_dir=tmp_path)
    assert outcome["classified"] == 15
    assert await classification_count(factory) == 15
    async with factory() as db:
        state = await db.scalar(select(BackgroundJob).where(BackgroundJob.idempotency_key == "topics:active-model"))
        assert state.payload["active_model_id"] == "model-next"
        assert await db.scalar(select(TopicClassification.id).where(
            TopicClassification.question_id == payload["question_ids"][0])) is None
    assert (tmp_path / (outcome["stage_path"].split("\\")[-1])).exists()


@pytest.mark.asyncio
async def test_empty_and_truncated_inputs_are_durable_skips(factory):
    ids = await seed_pool_questions(factory, 16)
    async with factory.begin() as db:
        (await db.get(LowConfidenceQuestion, ids[0])).raw_question = "  "
    class TruncatingClient(FakeClient):
        async def classify(self, items, *, expected_model_id):
            response = await super().classify(items, expected_model_id=expected_model_id)
            response["items"][0]["truncated"] = True
            return response
    payload = {"question_ids": ids, "model_id": "model-test",
               "taxonomy_sha256": load_taxonomy().sha256, "force": False}
    result = await classify_topic_batch(factory, TruncatingClient(), payload)
    assert result == {"classified": 14, "skipped": 2, "stale_or_deleted": 0}
    assert await classification_count(factory) == 14
    assert await enqueue_topic_batch(factory, force=True) is None
    async with factory() as db:
        markers = (await db.scalars(select(BackgroundJob).where(BackgroundJob.job_type == "topic_skip"))).all()
        assert {row.payload["reason"] for row in markers} == {"empty_redacted", "truncated"}
        assert all(row.status == "succeeded" for row in markers)


@pytest.mark.asyncio
async def test_lost_lease_cannot_publish_labels(factory):
    from app.jobs.runner import create_topic_job_runner
    ids = await seed_pool_questions(factory, 16)
    job_id = await enqueue_topic_batch(factory)
    class LeaseStealingClient(FakeClient):
        async def classify(self, items, *, expected_model_id):
            async with factory.begin() as db:
                job = await db.get(BackgroundJob, job_id)
                job.lease_owner = "new-owner"
            return await super().classify(items, expected_model_id=expected_model_id)
    assert await create_topic_job_runner(factory, LeaseStealingClient()).run_once()
    assert await classification_count(factory) == 0
    async with factory() as db:
        assert (await db.get(BackgroundJob, job_id)).lease_owner == "new-owner"


@pytest.mark.asyncio
async def test_legacy_results_without_control_record_require_reclassification(factory):
    ids = await seed_pool_questions(factory, 16)
    async with factory.begin() as db:
        db.add(TopicClassification(question_id=ids[0], labels=[load_taxonomy().labels[0]]))
    with pytest.raises(TopicServiceError, match="LegacyTopicResults"):
        await enqueue_topic_batch(factory)
    assert await classification_count(factory) == 1


@pytest.mark.asyncio
async def test_reclassify_job_is_persistent_and_pauses_batch_scheduler(factory):
    await seed_pool_questions(factory, 16)
    job_id = await enqueue_reclassify_all(factory, model_id="model-next")
    assert job_id is not None
    assert await enqueue_reclassify_all(factory, model_id="model-next") == job_id
    assert await enqueue_topic_batch(factory) is None
    async with factory() as db:
        job = await db.get(BackgroundJob, job_id)
        assert job.job_type == "topic_reclassify_all"
        assert job.status == "queued"
        assert job.payload["model_id"] == "model-next"


@pytest.mark.asyncio
async def test_reclassify_rejects_changed_base_version_after_inference(factory, tmp_path):
    payload = await seeded_topic_payload(factory, FakeClient(), count=16)
    await classify_topic_batch(factory, FakeClient(), payload)
    class ConcurrentActivation(FakeClient):
        async def classify(self, items, *, expected_model_id):
            async with factory.begin() as db:
                state = await db.scalar(select(BackgroundJob).where(
                    BackgroundJob.idempotency_key == "topics:active-model"))
                state.payload = {"active_model_id": "newer-model",
                                 "taxonomy_hash": load_taxonomy().sha256}
            return await super().classify(items, expected_model_id=expected_model_id)
    with pytest.raises(TopicServiceError, match="BaseTopicModelChanged"):
        await reclassify_all_topics(factory, ConcurrentActivation(), model_id="model-next", stage_dir=tmp_path)
    async with factory() as db:
        state = await db.scalar(select(BackgroundJob).where(BackgroundJob.idempotency_key == "topics:active-model"))
        assert state.payload["active_model_id"] == "newer-model"
    assert await classification_count(factory) == 16


@pytest.mark.asyncio
async def test_queued_reclassification_runs_with_target_health(factory, tmp_path, monkeypatch):
    from app.jobs.runner import create_topic_job_runner, run_topic_worker_once
    from app.topics.jobs import RECLASS_TYPE
    monkeypatch.setattr(settings, "topic_classification_enabled", True)
    monkeypatch.setattr(settings, "topic_model_id", "")
    await seed_pool_questions(factory, 16)
    job_id = await enqueue_reclassify_all(factory, model_id="model-next")
    class Approved(FakeClient):
        async def health(self):
            taxonomy = load_taxonomy()
            return {"ready": True, "production_ready": True,
                    "artifact_status": "approved_for_activation", "model_id": "model-next",
                    "taxonomy_version": taxonomy.version, "taxonomy_sha256": taxonomy.sha256}
    client = Approved()
    runner = create_topic_job_runner(factory, client, job_types=(RECLASS_TYPE,), stage_dir=tmp_path)
    assert await run_topic_worker_once(factory, client, runner)
    async with factory() as db:
        assert (await db.get(BackgroundJob, job_id)).status == "succeeded"
        state = await db.scalar(select(BackgroundJob).where(BackgroundJob.idempotency_key == "topics:active-model"))
        assert state.payload["active_model_id"] == "model-next"
    assert await classification_count(factory) == 16


@pytest.mark.asyncio
async def test_terminal_failed_batch_requires_explicit_linked_attempt(factory):
    from app.topics.jobs import retry_topic_batch
    await seed_pool_questions(factory, 16)
    job_id = await enqueue_topic_batch(factory)
    async with factory.begin() as db:
        job = await db.get(BackgroundJob, job_id)
        job.status = "failed"
        job.attempts = 5
    assert await enqueue_topic_batch(factory) is None
    retry_id = await retry_topic_batch(factory, job_id)
    assert retry_id != job_id
    async with factory() as db:
        retry = await db.get(BackgroundJob, retry_id)
        assert retry.payload["parent_job_id"] == job_id
        assert retry.status == "queued"


@pytest.mark.asyncio
async def test_failed_reclassification_requires_linked_manual_attempt(factory):
    from app.topics.jobs import retry_topic_job
    await seed_pool_questions(factory, 16)
    job_id = await enqueue_reclassify_all(factory, model_id="model-next")
    async with factory.begin() as db:
        job = await db.get(BackgroundJob, job_id)
        job.status = "failed"
        job.attempts = 5
    assert await enqueue_reclassify_all(factory, model_id="model-next") == job_id
    retry_id = await retry_topic_job(factory, job_id)
    async with factory() as db:
        job = await db.get(BackgroundJob, retry_id)
        assert job.payload["parent_job_id"] == job_id
        assert job.job_type == "topic_reclassify_all"
        assert job.status == "queued"


@pytest.mark.asyncio
async def test_unconfigured_model_cannot_run_queued_automatic_batch(factory, monkeypatch):
    from app.jobs.runner import run_topic_worker_once
    await seed_pool_questions(factory, 16)
    job_id = await enqueue_topic_batch(factory)
    monkeypatch.setattr(settings, "topic_classification_enabled", True)
    monkeypatch.setattr(settings, "topic_model_id", "")
    class Approved(FakeClient):
        async def health(self):
            taxonomy = load_taxonomy()
            return {"ready": True, "production_ready": True,
                    "artifact_status": "approved_for_activation", "model_id": "model-test",
                    "taxonomy_version": taxonomy.version, "taxonomy_sha256": taxonomy.sha256}
    assert not await run_topic_worker_once(factory, Approved())
    async with factory() as db:
        job = await db.get(BackgroundJob, job_id)
        assert job.status == "queued"
        assert job.attempts == 0


@pytest.mark.asyncio
async def test_changed_skipped_source_gets_new_finite_attempt(factory):
    ids = await seed_pool_questions(factory, 1)
    class Truncated(FakeClient):
        async def classify(self, items, *, expected_model_id):
            result = await super().classify(items, expected_model_id=expected_model_id)
            result["items"][0]["truncated"] = True
            return result
    first_id = await enqueue_topic_batch(factory, force=True)
    payload = await job_payload(factory, first_id)
    await classify_topic_batch(factory, Truncated(), payload)
    async with factory.begin() as db:
        (await db.get(BackgroundJob, first_id)).status = "succeeded"
    assert await enqueue_topic_batch(factory, force=True) is None
    async with factory.begin() as db:
        (await db.get(LowConfidenceQuestion, ids[0])).raw_question = "revised question"
    retry_id = await enqueue_topic_batch(factory, force=True)
    assert retry_id is not None and retry_id != first_id
    async with factory() as db:
        retry = await db.get(BackgroundJob, retry_id)
        assert retry.payload["parent_job_id"] == first_id
    assert await classify_topic_batch(factory, FakeClient(), await job_payload(factory, retry_id)) == {
        "classified": 1, "skipped": 0, "stale_or_deleted": 0}


@pytest.mark.asyncio
async def test_changed_failed_batch_does_not_auto_retry(factory):
    ids = await seed_pool_questions(factory, 1)
    job_id = await enqueue_topic_batch(factory, force=True)
    async with factory.begin() as db:
        (await db.get(BackgroundJob, job_id)).status = "failed"
        (await db.get(LowConfidenceQuestion, ids[0])).raw_question = "edited after failure"
    assert await enqueue_topic_batch(factory, force=True) is None


@pytest.mark.asyncio
async def test_ordinary_chat_does_not_call_topic_runtime(monkeypatch, tmp_path):
    from tests.integration.test_workflow_chat import build_service
    from app.topics.client import TopicClient

    async def unavailable(*args, **kwargs):
        raise AssertionError("chat must not call topic runtime")

    monkeypatch.setattr(TopicClient, "health", unavailable)
    monkeypatch.setattr(TopicClient, "classify", unavailable)
    service, _, _ = build_service(
        monkeypatch, intents={"shipping fee": "product_consultation"},
        checkpoint_path=tmp_path / "chat-state.db",
    )
    try:
        events = [event async for event in service.stream_chat("topic-isolated", "shipping fee", object())]
        assert any(event["type"] == "chunk" for event in events)
    finally:
        await service.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("old_status", ["queued", "running"])
async def test_model_switch_retires_old_batch_and_new_batch_can_queue(factory, tmp_path, monkeypatch, old_status):
    from app.jobs.runner import create_topic_job_runner
    from app.topics.jobs import RECLASS_TYPE
    await seed_pool_questions(factory, 16)
    old_job_id = await enqueue_topic_batch(factory)
    async with factory.begin() as db:
        old = await db.get(BackgroundJob, old_job_id)
        old.status = old_status
        if old_status == "running":
            old.lease_owner = "old-worker"
    await enqueue_reclassify_all(factory, model_id="model-next")
    assert await create_topic_job_runner(
        factory, FakeClient(), job_types=(RECLASS_TYPE,), stage_dir=tmp_path
    ).run_once()
    async with factory() as db:
        old = await db.get(BackgroundJob, old_job_id)
        assert old.status == "failed"
        assert old.lease_owner is None
        assert old.error_summary == "TopicModelSuperseded"
    monkeypatch.setattr(settings, "topic_model_id", "model-next")
    await seed_pool_questions(factory, 16)
    new_job_id = await enqueue_topic_batch(factory)
    assert new_job_id is not None and new_job_id != old_job_id


@pytest.mark.asyncio
async def test_terminal_changed_raw_retry_does_not_auto_recur(factory):
    ids = await seed_pool_questions(factory, 1)
    first_id = await enqueue_topic_batch(factory, force=True)
    await classify_topic_batch(factory, FakeClient(), await job_payload(factory, first_id))
    async with factory.begin() as db:
        (await db.get(BackgroundJob, first_id)).status = "succeeded"
        await db.delete(await db.get(TopicClassification, 1))
        (await db.get(LowConfidenceQuestion, ids[0])).raw_question = "changed"
    retry_id = await enqueue_topic_batch(factory, force=True)
    assert retry_id is not None
    async with factory.begin() as db:
        retry = await db.get(BackgroundJob, retry_id)
        retry.status = "failed"
        retry.attempts = 5
    for _ in range(4):
        assert await enqueue_topic_batch(factory, force=True) is None
    async with factory() as db:
        jobs = (await db.scalars(select(BackgroundJob).where(
            BackgroundJob.job_type == "topic_classify_batch"))).all()
        assert len(jobs) == 2


@pytest.mark.asyncio
async def test_repeated_manual_batch_retry_is_single_child_and_switch_blocks_it(factory):
    from app.topics.jobs import retry_topic_job
    await seed_pool_questions(factory, 16)
    parent_id = await enqueue_topic_batch(factory)
    async with factory.begin() as db:
        (await db.get(BackgroundJob, parent_id)).status = "failed"
    first_child = await retry_topic_job(factory, parent_id)
    assert await retry_topic_job(factory, parent_id) == first_child
    async with factory.begin() as db:
        (await db.get(BackgroundJob, first_child)).status = "failed"
    await enqueue_reclassify_all(factory, model_id="model-next")
    with pytest.raises(TopicServiceError, match="Reclassification"):
        await retry_topic_job(factory, parent_id)


@pytest.mark.asyncio
async def test_http_timeout_records_retry_and_no_labels(factory):
    from app.jobs.runner import create_topic_job_runner
    from app.topics.client import TopicClient

    await seed_pool_questions(factory, 16)
    job_id = await enqueue_topic_batch(factory)
    async def timeout(_request):
        raise httpx.ReadTimeout("local runtime timeout")
    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout)) as http:
        client = TopicClient("http://127.0.0.1:8020", http_client=http)
        assert await create_topic_job_runner(factory, client).run_once()
    assert await classification_count(factory) == 0
    async with factory() as db:
        job = await db.get(BackgroundJob, job_id)
        assert job.status == "queued"
        assert job.error_summary == "TopicServiceError"
        assert job.attempts == 1


@pytest.mark.asyncio
async def test_ready_ordinary_worker_run_persists_batch(factory, monkeypatch):
    from app.jobs.runner import run_topic_worker_once
    monkeypatch.setattr(settings, "topic_classification_enabled", True)
    await seed_pool_questions(factory, 16)
    class Approved(FakeClient):
        async def health(self):
            taxonomy = load_taxonomy()
            return {"ready": True, "production_ready": True,
                    "artifact_status": "approved_for_activation", "model_id": "model-test",
                    "taxonomy_version": taxonomy.version, "taxonomy_sha256": taxonomy.sha256}
    assert await run_topic_worker_once(factory, Approved())
    assert await classification_count(factory) == 16
    async with factory() as db:
        job = await db.scalar(select(BackgroundJob).where(BackgroundJob.job_type == "topic_classify_batch"))
        assert job.status == "succeeded"


@pytest.mark.asyncio
async def test_topic_and_review_jobs_progress_while_evaluation_waits(factory, monkeypatch):
    from app.jobs.runner import JobRunner, run_topic_worker_once
    from app.repositories.background_job_repo import BackgroundJobRepository
    monkeypatch.setattr(settings, "topic_classification_enabled", True)
    await seed_pool_questions(factory, 16)
    async with factory.begin() as db:
        repo = BackgroundJobRepository(db)
        evaluation = await repo.enqueue("evaluation", {}, "slow-eval-topic-test", "manual")
        review = await repo.enqueue("review_low_confidence", {}, "review-topic-test", "manual")
        evaluation_id, review_id = evaluation.id, review.id
    entered, release = asyncio.Event(), asyncio.Event()
    async def slow(_payload):
        entered.set()
        await release.wait()
    async def quick(_payload):
        return None
    class Approved(FakeClient):
        async def health(self):
            taxonomy = load_taxonomy()
            return {"ready": True, "production_ready": True,
                    "artifact_status": "approved_for_activation", "model_id": "model-test",
                    "taxonomy_version": taxonomy.version, "taxonomy_sha256": taxonomy.sha256}
    eval_runner = JobRunner(factory, handlers={"evaluation": slow}, job_types=("evaluation",))
    review_runner = JobRunner(factory, handlers={"review_low_confidence": quick},
                              job_types=("review_low_confidence",))
    eval_task = asyncio.create_task(eval_runner.run_once())
    try:
        await asyncio.wait_for(entered.wait(), 2)
        assert await run_topic_worker_once(factory, Approved())
        assert await review_runner.run_once()
        assert not eval_task.done()
        assert await classification_count(factory) == 16
        async with factory() as db:
            assert (await db.get(BackgroundJob, evaluation_id)).status == "running"
            assert (await db.get(BackgroundJob, review_id)).status == "succeeded"
    finally:
        release.set()
        await eval_task


@pytest.mark.asyncio
async def test_concurrent_manual_retries_share_one_child(factory):
    from app.topics.jobs import retry_topic_job
    await seed_pool_questions(factory, 16)
    parent_id = await enqueue_topic_batch(factory)
    async with factory.begin() as db:
        (await db.get(BackgroundJob, parent_id)).status = "failed"
    children = await asyncio.gather(
        retry_topic_job(factory, parent_id), retry_topic_job(factory, parent_id)
    )
    assert children[0] == children[1]
    async with factory() as db:
        rows = (await db.scalars(select(BackgroundJob).where(
            BackgroundJob.job_type == "topic_classify_batch"))).all()
        assert len(rows) == 2


@pytest.mark.asyncio
async def test_concurrent_batch_enqueue_and_switch_never_queue_after_switch(factory):
    await seed_pool_questions(factory, 16)
    # Establish the control row before the two transactions contend on it.
    first_id = await enqueue_topic_batch(factory)
    async with factory.begin() as db:
        (await db.get(BackgroundJob, first_id)).status = "succeeded"
    await seed_pool_questions(factory, 16)
    batch_result, switch_id = await asyncio.gather(
        enqueue_topic_batch(factory), enqueue_reclassify_all(factory, model_id="model-next")
    )
    assert switch_id is not None
    async with factory() as db:
        switch = await db.get(BackgroundJob, switch_id)
        assert switch.status == "queued"
        active_batches = (await db.scalars(select(BackgroundJob).where(
            BackgroundJob.job_type == "topic_classify_batch",
            BackgroundJob.status.in_(("queued", "running")),
        ))).all()
        assert len(active_batches) <= 1
        if batch_result is not None:
            assert active_batches[0].id == batch_result


@pytest.mark.asyncio
async def test_reclassification_retry_repeats_and_concurrent_calls_share_child(factory):
    from app.topics.jobs import retry_topic_job
    parent_id = await enqueue_reclassify_all(factory, model_id="model-next")
    async with factory.begin() as db:
        (await db.get(BackgroundJob, parent_id)).status = "failed"
    first_children = await asyncio.gather(*(retry_topic_job(factory, parent_id) for _ in range(2)))
    child_id = first_children[0]
    assert first_children == [child_id, child_id]
    children = await asyncio.gather(*(retry_topic_job(factory, parent_id) for _ in range(2)))
    assert children == [child_id, child_id]
    async with factory.begin() as db:
        (await db.get(BackgroundJob, child_id)).status = "failed"
    grandchild = await retry_topic_job(factory, child_id)
    assert grandchild != child_id
    async with factory() as db:
        assert (await db.get(BackgroundJob, grandchild)).payload["parent_job_id"] == child_id


@pytest.mark.asyncio
async def test_reclassification_commit_survives_crash_before_runner_completion(factory, tmp_path):
    from app.jobs.runner import JobRunner, create_topic_job_runner
    from app.topics.jobs import RECLASS_TYPE, active_topic_model
    await seed_pool_questions(factory, 1)
    job_id = await enqueue_reclassify_all(factory, model_id="model-next")

    async def commit_then_crash(payload):
        await reclassify_all_topics(factory, FakeClient(), model_id="model-next",
                                   job_payload=payload, stage_dir=tmp_path)
        raise asyncio.CancelledError("controlled process interruption after commit")

    runner = JobRunner(factory, handlers={RECLASS_TYPE: commit_then_crash}, job_types=(RECLASS_TYPE,))
    with pytest.raises(asyncio.CancelledError):
        await runner.run_once()
    async with factory() as db:
        job = await db.get(BackgroundJob, job_id)
        assert job.status == "succeeded"
        assert job.completed_at is not None and job.lease_owner is None and job.lease_until is None
        assert job.attempts == 1 and job.error_summary is None
    assert (await active_topic_model(factory))["active_model_id"] == "model-next"
    assert await classification_count(factory) == 1
    assert not await create_topic_job_runner(factory, BrokenClient(), stage_dir=tmp_path).run_once()


@pytest.mark.asyncio
async def test_status_keeps_counts_and_identity_in_cutover_snapshot(factory, tmp_path, monkeypatch):
    from app.repositories.topic_classification_repo import TopicClassificationRepository
    from app.topics.operations import topic_status
    from sqlalchemy import text
    # WAL permits the controlled writer to commit while the status reader holds its snapshot.
    async with factory() as db:
        await db.execute(text("PRAGMA journal_mode=WAL"))
    payload = await seeded_topic_payload(factory, FakeClient(), count=1)
    await classify_topic_batch(factory, FakeClient(), payload)
    counts_read, switched = asyncio.Event(), asyncio.Event()
    original = TopicClassificationRepository.summary

    async def paused_summary(repo):
        summary = await original(repo)
        counts_read.set()
        await asyncio.wait_for(switched.wait(), 5)
        return summary

    monkeypatch.setattr(TopicClassificationRepository, "summary", paused_summary)
    monkeypatch.setattr(settings, "topic_classification_enabled", False)
    task = asyncio.create_task(topic_status(factory, FakeClient()))
    await asyncio.wait_for(counts_read.wait(), 5)
    try:
        await reclassify_all_topics(factory, FakeClient(), model_id="model-next", stage_dir=tmp_path)
    finally:
        switched.set()
    status = await task
    assert status["classified_questions"] == 1
    assert status["active_model_id"] == "model-test"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["batch", "reclassify"])
async def test_cli_retry_queues_failed_parent_through_approval_gates(factory, monkeypatch, kind):
    from scripts.ch10_cli import topics_command
    from app import database
    from app.topics.client import TopicClient
    await seed_pool_questions(factory, 1)
    parent_id = (await enqueue_topic_batch(factory, force=True) if kind == "batch"
                 else await enqueue_reclassify_all(factory, model_id="model-test"))
    async with factory.begin() as db:
        (await db.get(BackgroundJob, parent_id)).status = "failed"
    monkeypatch.setattr(database, "AsyncSessionLocal", factory)
    monkeypatch.setattr(database, "engine", factory.kw["bind"])
    taxonomy = load_taxonomy()

    async def approved(_self):
        return {"ready": True, "production_ready": True, "artifact_status": "approved_for_activation",
                "model_id": "model-test", "taxonomy_version": taxonomy.version, "taxonomy_sha256": taxonomy.sha256}

    monkeypatch.setattr(TopicClient, "health", approved)
    monkeypatch.setattr(settings, "topic_classification_enabled", False)
    assert (await topics_command("retry", job_id=parent_id))["status"] == "unavailable"
    monkeypatch.setattr(settings, "topic_classification_enabled", True)
    result = await topics_command("retry", job_id=parent_id)
    assert result["status"] == "queued" and result["job_id"] != parent_id
    assert await topics_command("retry", job_id=parent_id) == result
    async with factory.begin() as db:
        child = await db.get(BackgroundJob, result["job_id"])
        assert child.payload["parent_job_id"] == parent_id and child.status == "queued"
        child.status = "failed"
    assert (await topics_command("retry", job_id=parent_id))["status"] == "unavailable"
    assert (await topics_command("retry", job_id=result["job_id"]))["status"] == "queued"


@pytest.mark.asyncio
@pytest.mark.parametrize("override", [
    {"ready": False}, {"production_ready": False}, {"artifact_status": "human_reviewed_candidate"},
    {"model_id": "wrong-model"}, {"taxonomy_version": "wrong-version"}, {"taxonomy_sha256": "wrong-hash"},
])
async def test_retry_rejects_unapproved_health_without_creating_child(factory, monkeypatch, override):
    from app.topics.operations import queue_retry
    monkeypatch.setattr(settings, "topic_classification_enabled", True)
    await seed_pool_questions(factory, 1)
    parent_id = await enqueue_topic_batch(factory, force=True)
    async with factory.begin() as db:
        (await db.get(BackgroundJob, parent_id)).status = "failed"
    taxonomy = load_taxonomy()

    class Unapproved:
        async def health(self):
            return {"ready": True, "production_ready": True, "artifact_status": "approved_for_activation",
                    "model_id": "model-test", "taxonomy_version": taxonomy.version,
                    "taxonomy_sha256": taxonomy.sha256, **override}

    with pytest.raises(TopicServiceError):
        await queue_retry(factory, Unapproved(), parent_job_id=parent_id)
    async with factory() as db:
        assert await db.scalar(select(func.count()).select_from(BackgroundJob).where(
            BackgroundJob.idempotency_key == f"topics:retry:{parent_id}")) == 0


@pytest.mark.asyncio
async def test_reclassification_retry_existing_child_still_checks_base(factory):
    from app.topics.jobs import retry_topic_job
    parent_id = await enqueue_reclassify_all(factory, model_id="model-next")
    async with factory.begin() as db:
        (await db.get(BackgroundJob, parent_id)).status = "failed"
    await retry_topic_job(factory, parent_id)
    async with factory.begin() as db:
        state = await db.scalar(select(BackgroundJob).where(BackgroundJob.idempotency_key == "topics:active-model"))
        state.payload = {"active_model_id": "newer-model", "taxonomy_hash": load_taxonomy().sha256}
    with pytest.raises(TopicServiceError, match="BaseTopicModelChanged"):
        await retry_topic_job(factory, parent_id)
