"""Persistence for questions that the knowledge workflow cannot answer."""

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.models.db_models import LowConfidenceQuestion


class LowConfidenceRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def add(
        self,
        conversation_id: int | None,
        raw_question: str,
        source: str,
        reason: str | None,
        retrieved_chunks: list[dict] | None = None,
        source_message_id: int | None = None,
    ) -> LowConfidenceQuestion:
        if source_message_id is not None:
            existing = await self.session.scalar(
                select(LowConfidenceQuestion).where(
                    LowConfidenceQuestion.source == source,
                    LowConfidenceQuestion.source_message_id == source_message_id,
                ).with_for_update()
            )
            if existing is not None:
                return existing
        row = LowConfidenceQuestion(
            conversation_id=conversation_id,
            raw_question=raw_question,
            source=source,
            reason=reason,
            retrieved_chunks=retrieved_chunks,
            source_message_id=source_message_id,
        )
        try:
            async with self.session.begin_nested():
                self.session.add(row)
                await self.session.flush([row])
        except IntegrityError:
            if source_message_id is None:
                raise
            existing = await self.session.scalar(
                select(LowConfidenceQuestion).where(
                    LowConfidenceQuestion.source == source,
                    LowConfidenceQuestion.source_message_id == source_message_id,
                ).with_for_update()
            )
            if existing is None:
                raise
            return existing
        return row
