"""Persistence helpers for completed ch04 evaluation rounds."""

from collections.abc import Mapping, Sequence

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import EvalRun


class EvalRunRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def record(
        self, triggered_by: str, dataset_size: int, metrics: Mapping
    ) -> EvalRun:
        allowed = set(EvalRun.__table__.c.triggered_by.type.enums)
        if triggered_by not in allowed:
            raise ValueError("invalid eval trigger")
        if not isinstance(dataset_size, int) or dataset_size < 0:
            raise ValueError("dataset_size must be non-negative")
        if not isinstance(metrics, Mapping):
            raise ValueError("metrics must be a mapping")
        row = EvalRun(
            triggered_by=triggered_by,
            dataset_size=dataset_size,
            metrics=dict(metrics),
        )
        self.session.add(row)
        await self.session.flush()
        return row

    async def list_recent(self, limit: int = 100) -> Sequence[EvalRun]:
        if limit < 1:
            raise ValueError("limit must be positive")
        result = await self.session.scalars(
            select(EvalRun)
            .order_by(EvalRun.created_at.desc(), EvalRun.id.desc())
            .limit(min(limit, 500))
        )
        return list(result)
