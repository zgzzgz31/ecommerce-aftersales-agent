from datetime import datetime

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base


@pytest_asyncio.fixture
async def session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    yield factory
    await engine.dispose()


@pytest.mark.asyncio
async def test_eval_run_repository_records_metrics_and_lists_newest_first(session_factory):
    from app.repositories.eval_run_repo import EvalRunRepository

    async with session_factory.begin() as session:
        repo = EvalRunRepository(session)
        older = await repo.record("定时", 2, {"accuracy": 0.5})
        older.created_at = datetime(2026, 10, 18, 8, 0, 0)
        newer = await repo.record("手动", 3, {"accuracy": 0.75})
        newer.created_at = datetime(2026, 10, 18, 9, 0, 0)

    async with session_factory() as session:
        rows = await EvalRunRepository(session).list_recent()
        assert [row.id for row in rows] == [newer.id, older.id]
        assert rows[0].triggered_by == "手动"
        assert rows[0].dataset_size == 3
        assert rows[0].metrics == {"accuracy": 0.75}


@pytest.mark.asyncio
async def test_eval_run_repository_rejects_incomplete_metrics(session_factory):
    from app.repositories.eval_run_repo import EvalRunRepository

    async with session_factory.begin() as session:
        with pytest.raises(ValueError, match="metrics"):
            await EvalRunRepository(session).record("手动", 0, None)
