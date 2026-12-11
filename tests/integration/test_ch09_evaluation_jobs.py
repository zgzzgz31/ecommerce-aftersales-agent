from datetime import datetime, timedelta

import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.models.db_models import BackgroundJob, EvalRun


@pytest_asyncio.fixture
async def session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    yield factory
    await engine.dispose()


@pytest.mark.asyncio
async def test_daily_evaluation_enqueue_is_idempotent_per_local_date(session_factory, monkeypatch):
    from app.jobs.runner import enqueue_maintenance_jobs

    monkeypatch.setattr("app.jobs.runner.settings.evaluation_timezone", "Asia/Shanghai")
    await enqueue_maintenance_jobs(session_factory, datetime(2026, 10, 18, 0, 1, 0), include_evaluation=True)
    await enqueue_maintenance_jobs(session_factory, datetime(2026, 10, 18, 15, 59, 0), include_evaluation=True)

    async with session_factory() as session:
        jobs = list((await session.scalars(select(BackgroundJob))).all())
        daily = [job for job in jobs if job.job_type == "evaluation"]
        assert len(daily) == 1
        assert daily[0].idempotency_key == "evaluation:2026-10-18"
        assert daily[0].trigger_source == "scheduled"


@pytest.mark.asyncio
async def test_evaluation_job_persists_only_complete_success_and_reclaims_lease(session_factory):
    from app.jobs.runner import JobRunner
    from app.repositories.background_job_repo import BackgroundJobRepository

    async with session_factory.begin() as session:
        job = await BackgroundJobRepository(session).enqueue(
            "evaluation", {"triggered_by": "手动"}, "evaluation:manual:1", "manual"
        )

    calls = []

    async def evaluate(payload):
        calls.append(payload)
        async with session_factory.begin() as session:
            from app.repositories.eval_run_repo import EvalRunRepository

            await EvalRunRepository(session).record("手动", 2, {"score": 0.9})

    runner = JobRunner(session_factory, worker_id="eval-a", handlers={"evaluation": evaluate})
    assert await runner.run_once() is True
    assert calls == [{"triggered_by": "手动"}]
    async with session_factory() as session:
        persisted = await session.get(BackgroundJob, job.id)
        assert persisted.status == "succeeded"
        assert (await session.scalars(select(EvalRun))).all()[0].metrics == {"score": 0.9}

    async with session_factory.begin() as session:
        crashed = await BackgroundJobRepository(session).enqueue(
            "evaluation", {"triggered_by": "手动"}, "evaluation:manual:2", "manual"
        )
        claimed = await BackgroundJobRepository(session).claim_one("old-worker", datetime.utcnow())
        assert claimed.id == crashed.id

    recovered_calls = []

    async def recovered(payload):
        recovered_calls.append(payload)

    restarted = JobRunner(session_factory, worker_id="new-worker", handlers={"evaluation": recovered})
    assert await restarted.run_once() is False
    async with session_factory.begin() as session:
        row = await session.get(BackgroundJob, crashed.id)
        row.lease_until = datetime.utcnow() - timedelta(seconds=1)
    assert await restarted.run_once() is True
    assert recovered_calls == [{"triggered_by": "手动"}]


@pytest.mark.asyncio
async def test_failed_evaluation_job_does_not_create_eval_run(session_factory):
    from app.jobs.runner import JobRunner
    from app.repositories.background_job_repo import BackgroundJobRepository

    async with session_factory.begin() as session:
        await BackgroundJobRepository(session).enqueue("evaluation", {}, "evaluation:failure", "manual")

    async def failing(_payload):
        raise RuntimeError("model unavailable")

    runner = JobRunner(session_factory, worker_id="eval-fail", handlers={"evaluation": failing})
    assert await runner.run_once() is True
    async with session_factory() as session:
        assert list((await session.scalars(select(EvalRun))).all()) == []


@pytest.mark.asyncio
async def test_evaluation_service_records_fake_complete_round(session_factory):
    from app.services.evaluation_job_service import EvaluationJobService

    async def fake_evaluator(_payload):
        return object(), 2, {"score": 0.91}

    result = await EvaluationJobService(session_factory, evaluator=fake_evaluator).run(
        {"triggered_by": "手动"}
    )
    assert result["dataset_size"] == 2
    async with session_factory() as session:
        row = await session.scalar(select(EvalRun))
        assert row.triggered_by == "手动"
        assert row.metrics == {"score": 0.91}


@pytest.mark.asyncio
async def test_evaluation_service_failure_does_not_record_fake_round(session_factory):
    from app.services.evaluation_job_service import EvaluationJobService

    async def fake_failure(_payload):
        raise RuntimeError("fake model unavailable")

    with pytest.raises(RuntimeError, match="fake model unavailable"):
        await EvaluationJobService(session_factory, evaluator=fake_failure).run(
            {"triggered_by": "手动"}
        )
    async with session_factory() as session:
        assert list((await session.scalars(select(EvalRun))).all()) == []


@pytest.mark.asyncio
async def test_admin_evaluation_routes_enqueue_and_return_trends(session_factory, monkeypatch):
    from app.api.admin_routes import router
    from app.config import settings
    from app.repositories.eval_run_repo import EvalRunRepository

    async with session_factory.begin() as session:
        repo = EvalRunRepository(session)
        first = await repo.record("定时", 1, {"score": 0.1})
        first.created_at = datetime(2026, 10, 18, 8, 0, 0)
        second = await repo.record("手动", 2, {"score": 0.2})
        second.created_at = datetime(2026, 10, 18, 9, 0, 0)

    async def override_get_db():
        async with session_factory() as session:
            yield session

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(settings, "admin_token", "secret")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/api/admin/evaluations", headers={"X-Admin-Token": "secret"})
        trend = await client.get("/api/admin/evaluations", headers={"X-Admin-Token": "secret"})
    assert response.status_code == 200
    assert response.json()["status"] in {"queued", "running"}
    assert trend.status_code == 200
    assert [item["metrics"] for item in trend.json()["eval_runs"]] == [{"score": 0.2}, {"score": 0.1}]
