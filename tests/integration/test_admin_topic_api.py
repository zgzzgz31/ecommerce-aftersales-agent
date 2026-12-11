import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy import event, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.api.admin_routes import router
from app.config import settings
from app.database import Base, get_db
from app.models.db_models import BackgroundJob, LowConfidenceQuestion
from app.repositories.background_job_repo import BackgroundJobRepository
from app.repositories.topic_classification_repo import TopicClassificationRepository
from app.topics.taxonomy import load_taxonomy


@pytest_asyncio.fixture
async def api_client(tmp_path, monkeypatch):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'admin-topics.db'}")
    @event.listens_for(engine.sync_engine, "connect")
    def foreign_keys(connection, _):
        connection.execute("PRAGMA foreign_keys=ON")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    app = FastAPI()
    app.include_router(router)

    async def isolated_db():
        async with factory() as session:
            yield session

    app.dependency_overrides[get_db] = isolated_db
    monkeypatch.setattr(settings, "admin_token", "topic-secret")
    monkeypatch.setattr(settings, "topic_classification_enabled", False)
    monkeypatch.setattr(settings, "topic_model_id", "model-test")
    monkeypatch.setattr(settings, "topic_classification_min_batch", 16)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client, factory
    await engine.dispose()


def auth():
    return {"X-Admin-Token": "topic-secret"}


async def seed(factory):
    async with factory.begin() as session:
        rows = [LowConfidenceQuestion(raw_question=f"raw {index}", source="self_check") for index in range(3)]
        session.add_all(rows)
        await session.flush()
        repo = TopicClassificationRepository(session)
        a, b = load_taxonomy().labels[:2]
        await repo.save_batch([
            {"question_id": rows[0].id, "labels": [a, b]},
            {"question_id": rows[1].id, "labels": [a]},
        ])
    return a, b


@pytest.mark.asyncio
async def test_auth_taxonomy_and_empty_summary(api_client):
    client, _ = api_client
    for path in ("/api/admin/topic-taxonomy", "/api/admin/topics", "/api/admin/topics/questions"):
        assert (await client.get(path)).status_code == 401
        assert (await client.get(path, params={"token": "topic-secret"})).status_code == 401
    assert (await client.post("/api/admin/topics/jobs", json={"force": True, "token": "topic-secret"})).status_code == 401
    taxonomy = (await client.get("/api/admin/topic-taxonomy", headers=auth())).json()
    assert taxonomy["version"] == load_taxonomy().version
    assert taxonomy["sha256"] == load_taxonomy().sha256
    assert taxonomy["labels"] == list(load_taxonomy().labels)
    response = await client.get("/api/admin/topics", headers=auth())
    assert response.status_code == 200
    data = response.json()
    assert (data["total_questions"], data["classified_questions"], data["pending_questions"], data["label_assignments"]) == (0, 0, 0, 0)
    assert len(data["counts"]) == 17
    assert data["active_model_id"] is None
    assert data["service_ready"] is False


@pytest.mark.asyncio
async def test_multilabel_filter_paging_and_whitelist(api_client):
    client, factory = api_client
    a, b = await seed(factory)
    data = (await client.get("/api/admin/topics", headers=auth())).json()
    assert (data["total_questions"], data["classified_questions"], data["pending_questions"], data["label_assignments"]) == (3, 2, 1, 3)
    assert data["counts"][:2] == [{"label": a, "count": 2}, {"label": b, "count": 1}]
    page = (await client.get("/api/admin/topics/questions", headers=auth(), params={"label": a, "limit": 1, "offset": 1})).json()
    assert page["total"] == 2 and len(page["items"]) == 1
    assert set(page["items"][0]) == {"question_id", "raw_question", "labels", "classified_at", "source", "matched_review_id"}
    assert (await client.get("/api/admin/topics/questions", headers=auth(), params={"label": b})).json()["total"] == 1
    assert (await client.get("/api/admin/topics/questions", headers=auth(), params={"label": ""})).json()["total"] == 2
    assert (await client.get("/api/admin/topics/questions", headers=auth(), params={"label": "bad"})).status_code == 422


@pytest.mark.asyncio
async def test_disabled_actions_keep_saved_stats_and_do_not_create_jobs(api_client):
    client, factory = api_client
    await seed(factory)
    before = (await client.get("/api/admin/topics", headers=auth())).json()
    assert (await client.post("/api/admin/topics/jobs", headers=auth(), json={"force": True})).status_code == 503
    assert (await client.post("/api/admin/topics/reclassify", headers=auth(), json={"model_id": "model-test"})).status_code == 503
    after = (await client.get("/api/admin/topics", headers=auth())).json()
    assert after["counts"] == before["counts"]
    async with factory() as session:
        assert not (await session.scalars(select(BackgroundJob).where(BackgroundJob.job_type.in_(("topic_classify_batch", "topic_reclassify_all"))))).all()


@pytest.mark.asyncio
async def test_approved_health_queues_real_jobs_and_rejects_none(api_client, monkeypatch):
    client, factory = api_client
    monkeypatch.setattr(settings, "topic_classification_enabled", True)
    taxonomy = load_taxonomy()
    class ApprovedClient:
        async def health(self):
            return {"ready": True, "production_ready": True, "artifact_status": "approved_for_activation",
                    "model_id": "model-test", "taxonomy_version": taxonomy.version, "taxonomy_sha256": taxonomy.sha256}
    monkeypatch.setattr("app.api.admin_topic_routes.TopicClient", lambda *a, **kw: ApprovedClient())
    assert (await client.post("/api/admin/topics/jobs", headers=auth(), json={"force": True})).status_code == 503
    async with factory.begin() as session:
        session.add(LowConfidenceQuestion(raw_question="tail", source="self_check"))
    queued = await client.post("/api/admin/topics/jobs", headers=auth(), json={"force": True})
    assert queued.status_code == 202
    async with factory() as session:
        assert (await session.get(BackgroundJob, queued.json()["job_id"])).status == "queued"
    switched = await client.post("/api/admin/topics/reclassify", headers=auth(), json={"model_id": "model-test"})
    assert switched.status_code == 503
    assert switched.json()["detail"] == "Target model is already active; no reclassification was queued"


@pytest.mark.asyncio
async def test_unapproved_health_rejected_without_queuing(api_client, monkeypatch):
    client, factory = api_client
    monkeypatch.setattr(settings, "topic_classification_enabled", True)
    taxonomy = load_taxonomy()
    class CandidateClient:
        async def health(self):
            return {"ready": True, "production_ready": False, "artifact_status": "human_reviewed_candidate",
                    "model_id": "model-test", "taxonomy_version": taxonomy.version, "taxonomy_sha256": taxonomy.sha256}
    monkeypatch.setattr("app.api.admin_topic_routes.TopicClient", lambda *a, **kw: CandidateClient())
    response = await client.post("/api/admin/topics/reclassify", headers=auth(), json={"model_id": "model-test"})
    assert response.status_code == 503
    async with factory() as session:
        assert not (await session.scalars(select(BackgroundJob).where(BackgroundJob.job_type == "topic_reclassify_all"))).all()


@pytest.mark.asyncio
async def test_reclassification_returns_durable_job_id(api_client, monkeypatch):
    client, factory = api_client
    monkeypatch.setattr(settings, "topic_classification_enabled", True)
    taxonomy = load_taxonomy()
    class ApprovedClient:
        async def health(self):
            return {"ready": True, "production_ready": True, "artifact_status": "approved_for_activation",
                    "model_id": "model-test", "taxonomy_version": taxonomy.version, "taxonomy_sha256": taxonomy.sha256}
    monkeypatch.setattr("app.api.admin_topic_routes.TopicClient", lambda *a, **kw: ApprovedClient())
    first = await client.post("/api/admin/topics/reclassify", headers=auth(), json={"model_id": "model-test"})
    assert first.status_code == 202
    job_id = first.json()["job_id"]
    assert isinstance(job_id, int)
    second = await client.post("/api/admin/topics/reclassify", headers=auth(), json={"model_id": "model-test"})
    assert second.status_code == 202 and second.json()["job_id"] == job_id
    async with factory() as session:
        job = await session.get(BackgroundJob, job_id)
        assert job.job_type == "topic_reclassify_all" and job.status == "queued"


@pytest.mark.asyncio
async def test_status_uses_persisted_model_when_runtime_is_candidate(api_client, monkeypatch):
    client, factory = api_client
    monkeypatch.setattr(settings, "topic_classification_enabled", True)
    async with factory.begin() as session:
        state = await BackgroundJobRepository(session).enqueue(
            "topic_model_state", {"active_model_id": "old-model", "taxonomy_hash": load_taxonomy().sha256},
            "topics:active-model", "system",
        )
        state.status = "succeeded"
    class CandidateClient:
        async def health(self):
            return {"ready": True, "production_ready": False, "model_id": "model-test"}
    monkeypatch.setattr("app.api.admin_topic_routes.TopicClient", lambda *a, **kw: CandidateClient())
    response = await client.get("/api/admin/topics", headers=auth())
    assert response.status_code == 200
    assert response.json()["active_model_id"] == "old-model"
    assert response.json()["service_ready"] is False
