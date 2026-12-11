"""Idempotent writes to the human review queue."""

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import LowConfidenceQuestion, ReviewQueue

PENDING_REVIEW_STATUS = ReviewQueue.__table__.c.review_status.type.enums[0]


class ReviewQueueRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def candidates(self, limit: int = 200) -> list[ReviewQueue]:
        result = await self.session.scalars(
            select(ReviewQueue)
            .where(ReviewQueue.review_status == PENDING_REVIEW_STATUS)
            .order_by(ReviewQueue.id)
            .limit(limit)
        )
        return list(result)

    async def list_pending_reviews(self, limit: int = 100) -> list[ReviewQueue]:
        return await self.list_reviews(PENDING_REVIEW_STATUS, limit)

    async def status_counts(self) -> dict[str, int]:
        counts = {status: 0 for status in ReviewQueue.__table__.c.review_status.type.enums}
        rows = await self.session.execute(
            select(ReviewQueue.review_status, func.count()).group_by(ReviewQueue.review_status)
        )
        counts.update({status: count for status, count in rows})
        return {**counts, '全部': sum(counts.values())}

    async def processing_counts(self) -> dict[str, int]:
        from app.jobs.runner import MAX_SOURCE_ATTEMPTS

        counts = dict.fromkeys(('pending', 'processing', 'retrying', 'failed'), 0)
        rows = await self.session.execute(
            select(LowConfidenceQuestion.processing_status,
                   LowConfidenceQuestion.processing_attempts, func.count())
            .where(LowConfidenceQuestion.matched_review_id.is_(None))
            .group_by(LowConfidenceQuestion.processing_status, LowConfidenceQuestion.processing_attempts)
        )
        for status, attempts, count in rows:
            if status == 'done':
                continue
            key = ('processing' if status == 'processing' else
                   'failed' if attempts >= MAX_SOURCE_ATTEMPTS else
                   'retrying' if attempts else 'pending')
            counts[key] += count
        return {**counts, 'total': sum(counts.values())}

    async def list_reviews(self, status: str = PENDING_REVIEW_STATUS, limit: int = 100) -> list[ReviewQueue]:
        statement = select(ReviewQueue)
        if status != '全部':
            statement = statement.where(ReviewQueue.review_status == status)
        result = await self.session.scalars(
            statement
            .order_by(ReviewQueue.occurrence_count.desc(), ReviewQueue.created_at, ReviewQueue.id)
            .limit(limit)
        )
        return list(result)

    async def get_review(self, review_id: int, *, for_update: bool = False) -> ReviewQueue | None:
        statement = select(ReviewQueue).where(ReviewQueue.id == review_id)
        if for_update:
            statement = statement.with_for_update()
        return await self.session.scalar(statement)

    async def list_review_sources(self, review_id: int) -> list[LowConfidenceQuestion]:
        result = await self.session.scalars(
            select(LowConfidenceQuestion)
            .where(LowConfidenceQuestion.matched_review_id == review_id)
            .order_by(LowConfidenceQuestion.id)
        )
        return list(result)

    async def upsert(
        self, normalized_question: str, suggested_answer: str, candidate_id: int | None = None
    ) -> ReviewQueue:
        if candidate_id is not None:
            row = await self.session.scalar(
                select(ReviewQueue)
                .where(ReviewQueue.id == candidate_id, ReviewQueue.review_status == PENDING_REVIEW_STATUS)
                .with_for_update()
            )
            if row is None:
                raise ValueError("review candidate no longer pending")
        else:
            row = await self.session.scalar(
                select(ReviewQueue)
                .where(
                    ReviewQueue.normalized_question == normalized_question,
                    ReviewQueue.review_status == PENDING_REVIEW_STATUS,
                )
                .order_by(ReviewQueue.id)
                .limit(1)
                .with_for_update()
            )
        if row is None:
            row = ReviewQueue(
                normalized_question=normalized_question,
                ai_suggested_answer=suggested_answer,
                occurrence_count=1,
            )
            self.session.add(row)
        else:
            row.occurrence_count += 1
            if not row.ai_suggested_answer:
                row.ai_suggested_answer = suggested_answer
        await self.session.flush()
        return row
