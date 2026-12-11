"""Idempotent persistence for faithfulness evaluation failures."""

from datetime import datetime

from sqlalchemy import select, update
from sqlalchemy.dialects.mysql import insert as mysql_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.knowledge.schemas import FaithCaseFailure
from app.models.db_models import FaithCase


def build_mysql_upsert(case: FaithCaseFailure, now: datetime):
    values = case.model_dump()
    statement = mysql_insert(FaithCase).values(
        **values,
        status="未解决",
        seen_count=1,
        first_seen_at=now,
        last_seen_at=now,
    )
    proposed = statement.inserted
    return statement.on_duplicate_key_update(
        bucket=proposed.bucket,
        query=proposed.query,
        strategy=proposed.strategy,
        answer=proposed.answer,
        reason=proposed.reason,
        citations=proposed.citations,
        judge_model=proposed.judge_model,
        status="未解决",
        seen_count=FaithCase.seen_count + 1,
        last_seen_at=now,
        resolution=None,
    )


class FaithCaseRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def record_failure(self, case: FaithCaseFailure) -> FaithCase:
        now = datetime.utcnow()
        if self.session.get_bind().dialect.name == "mysql":
            return await self._record_mysql(case, now)
        return await self._record_portable(case, now)

    async def _record_mysql(
        self, case: FaithCaseFailure, now: datetime
    ) -> FaithCase:
        statement = build_mysql_upsert(case, now)
        await self.session.execute(statement)
        result = await self.session.execute(
            select(FaithCase)
            .where(FaithCase.eval_id == case.eval_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        return result.scalar_one()

    async def _record_portable(
        self, case: FaithCaseFailure, now: datetime
    ) -> FaithCase:
        recurrence = (
            update(FaithCase)
            .where(FaithCase.eval_id == case.eval_id)
            .values(
                bucket=case.bucket,
                query=case.query,
                strategy=case.strategy,
                answer=case.answer,
                reason=case.reason,
                citations=case.citations,
                judge_model=case.judge_model,
                status="未解决",
                seen_count=FaithCase.seen_count + 1,
                last_seen_at=now,
                resolution=None,
            )
        )
        result = await self.session.execute(recurrence)
        if result.rowcount == 0:
            try:
                async with self.session.begin_nested():
                    self.session.add(
                        FaithCase(
                            **case.model_dump(),
                            status="未解决",
                            seen_count=1,
                            first_seen_at=now,
                            last_seen_at=now,
                        )
                    )
                    await self.session.flush()
            except IntegrityError:
                # Another transaction inserted the same eval_id after our
                # initial update; apply the recurrence atomically now.
                await self.session.execute(recurrence)

        refreshed = await self.session.execute(
            select(FaithCase)
            .where(FaithCase.eval_id == case.eval_id)
            .execution_options(populate_existing=True)
        )
        return refreshed.scalar_one()
