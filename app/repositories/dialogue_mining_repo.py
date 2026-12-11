"""Database operations used by incremental dialogue mining."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import String, and_, cast, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from app.knowledge.schemas import DialogueTurn, ExtractedQa
from app.models.db_models import (
    Conversation,
    KnowledgeJobCheckpoint,
    Message,
    QaExtractionStaging,
)


class DialogueMiningRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def list_inactive_conversation_ids(
        self, cutoff: datetime, limit: int
    ) -> list[int]:
        user_message = aliased(Message)
        assistant_message = aliased(Message)
        checkpoint_cursor = func.coalesce(KnowledgeJobCheckpoint.cursor_value, 0)
        has_complete_turn = (
            select(1)
            .select_from(user_message)
            .join(
                assistant_message,
                and_(
                    assistant_message.conversation_id
                    == user_message.conversation_id,
                    assistant_message.role == "assistant",
                    assistant_message.id > user_message.id,
                ),
            )
            .where(
                user_message.conversation_id == Conversation.id,
                user_message.role == "user",
                user_message.id > checkpoint_cursor,
            )
            .correlate(Conversation, KnowledgeJobCheckpoint)
            .exists()
        )
        result = await self.session.execute(
            select(Conversation.id)
            .join(Message, Message.conversation_id == Conversation.id)
            .outerjoin(
                KnowledgeJobCheckpoint,
                and_(
                    KnowledgeJobCheckpoint.task_name == "mine-dialogues",
                    KnowledgeJobCheckpoint.source_ref
                    == cast(Conversation.id, String),
                ),
            )
            .where(has_complete_turn)
            .group_by(Conversation.id, KnowledgeJobCheckpoint.cursor_value)
            .having(func.max(Message.created_at) < cutoff)
            .order_by(Conversation.id)
            .limit(limit)
        )
        return list(result.scalars())

    async def load_complete_turns(
        self, conversation_id: int, after_message_id: int | None
    ) -> list[DialogueTurn]:
        statement = select(Message).where(
            Message.conversation_id == conversation_id,
            Message.role != "tool",
        )
        if after_message_id is not None:
            statement = statement.where(Message.id > after_message_id)
        result = await self.session.execute(statement.order_by(Message.id))

        turns: list[DialogueTurn] = []
        pending_users: list[Message] = []
        for message in result.scalars():
            if message.role == "user":
                pending_users.append(message)
            elif message.role == "assistant" and pending_users:
                turns.append(
                    DialogueTurn(
                        user_message_ids=[user.id for user in pending_users],
                        assistant_message_id=message.id,
                        question="\n".join(user.content for user in pending_users),
                        answer=message.content,
                    )
                )
                pending_users = []
        return turns

    async def add_staging(self, batch_no: str, items: list[ExtractedQa]) -> None:
        self.session.add_all(
            [
                QaExtractionStaging(
                    batch_no=batch_no,
                    source_ref=item.source_ref,
                    category=item.category,
                    question=item.question,
                    answer=item.answer,
                )
                for item in items
            ]
        )
