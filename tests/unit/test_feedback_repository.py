import pytest
import pytest_asyncio
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models.db_models import Conversation, LowConfidenceQuestion, Message
from app.models.schemas import ConversationMessage
from app.repositories.low_confidence_repo import LowConfidenceRepository
from app.repositories.message_repo import MessageRepository


@pytest_asyncio.fixture
async def session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    yield factory
    await engine.dispose()


@pytest.mark.asyncio
async def test_assistant_message_keeps_source_user_id_and_evidence_snapshot(session_factory):
    async with session_factory() as session:
        conversation = Conversation(session_id="feedback-linked")
        session.add(conversation)
        await session.flush()
        repo = MessageRepository(session)
        user = await repo.add_message(conversation.id, "user", "邮费多少？")
        assistant = await repo.add_message(
            conversation.id,
            "assistant",
            "普通订单运费为 8 元。",
            source_user_message_id=user.id,
            retrieved_chunks=[{"chunk_id": 41, "score": 0.91, "answer": "普通订单运费为 8 元"}],
        )

        assert assistant.source_user_message_id == user.id
        assert assistant.retrieved_chunks[0]["chunk_id"] == 41


@pytest.mark.asyncio
async def test_feedback_upsert_is_idempotent_and_preserves_nullable_evidence(session_factory):
    async with session_factory() as session:
        conversation = Conversation(session_id="feedback-idempotent")
        session.add(conversation)
        await session.flush()
        repo = LowConfidenceRepository(session)
        first = await repo.add(
            conversation.id, "这个答复没解决我的问题", "user_feedback", "user_feedback",
            retrieved_chunks=None, source_message_id=123,
        )
        second = await repo.add(
            conversation.id, "重试不应重复入池", "user_feedback", "user_feedback",
            retrieved_chunks=None, source_message_id=123,
        )

        assert first.id == second.id
        assert await session.scalar(select(func.count(LowConfidenceQuestion.id))) == 1
        assert (await session.get(LowConfidenceQuestion, first.id)).retrieved_chunks is None


def test_legacy_conversation_message_is_not_feedback_eligible_by_default():
    from datetime import datetime

    message = ConversationMessage(
        id=19, role="assistant", content="legacy", created_at=datetime.now()
    )
    assert message.feedback_eligible is False
