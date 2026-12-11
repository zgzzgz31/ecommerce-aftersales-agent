"""Persistence helpers for append-only conversation summary segments."""

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import Conversation, ConversationSummary


class ConversationSummaryRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def list_for_conversation(self, conversation_id: int) -> list[ConversationSummary]:
        result = await self.session.execute(
            select(ConversationSummary)
            .where(ConversationSummary.conversation_id == conversation_id)
            .order_by(ConversationSummary.seq.asc())
        )
        return list(result.scalars().all())

    async def append(
        self,
        conversation_id: int,
        from_msg_id: int,
        upto_msg_id: int,
        content: str,
    ) -> ConversationSummary:
        content = (content or "").strip()
        if not content:
            raise ValueError("summary content must not be empty")
        if from_msg_id < 1 or upto_msg_id < from_msg_id:
            raise ValueError("summary message bounds are invalid")

        # Lock the parent row so concurrent appenders serialize sequence
        # allocation and the idempotency check for this conversation.
        conversation = await self.session.execute(
            select(Conversation)
            .where(Conversation.id == conversation_id)
            .with_for_update()
        )
        if conversation.scalar_one_or_none() is None:
            raise ValueError("conversation not found")

        existing = await self.session.execute(
            select(ConversationSummary).where(
                ConversationSummary.conversation_id == conversation_id,
                ConversationSummary.upto_msg_id == upto_msg_id,
            )
        )
        row = existing.scalar_one_or_none()
        if row is not None:
            return row
        max_seq = await self.session.scalar(
            select(func.max(ConversationSummary.seq)).where(
                ConversationSummary.conversation_id == conversation_id
            )
        )
        row = ConversationSummary(
            conversation_id=conversation_id,
            seq=(max_seq or 0) + 1,
            from_msg_id=from_msg_id,
            upto_msg_id=upto_msg_id,
            content=content,
        )
        self.session.add(row)
        await self.session.flush()
        return row
