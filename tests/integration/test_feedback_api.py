import pytest
import pytest_asyncio
from fastapi import HTTPException
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.api.routes import submit_feedback
from app.database import Base
from app.models.db_models import Conversation, LowConfidenceQuestion, Message
from app.models.schemas import FeedbackRequest
from app.repositories.message_repo import MessageRepository


@pytest_asyncio.fixture
async def db():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        yield session
    await engine.dispose()


@pytest.mark.asyncio
async def test_feedback_uses_linked_user_question_and_evidence_and_is_idempotent(db):
    conversation = Conversation(session_id="feedback-api", user_id="owner")
    db.add(conversation)
    await db.flush()
    repo = MessageRepository(db)
    user = await repo.add_message(conversation.id, "user", "我的商品几天能到？")
    assistant = await repo.add_message(
        conversation.id, "assistant", "暂时查不到时效。",
        source_user_message_id=user.id,
        retrieved_chunks=[{"chunk_id": 9, "score": 0.2, "answer": "物流说明"}],
    )
    request = FeedbackRequest(message_id=assistant.id, rating="down", visitor_id="owner")

    first = await submit_feedback(request, db)
    second = await submit_feedback(request, db)
    row = await db.scalar(select(LowConfidenceQuestion))

    assert first.status == second.status == "accepted"
    assert row.raw_question == "我的商品几天能到？"
    assert row.conversation_id == conversation.id
    assert row.source == "user_feedback"
    assert row.retrieved_chunks[0]["chunk_id"] == 9
    assert await db.scalar(select(func.count(LowConfidenceQuestion.id))) == 1


@pytest.mark.asyncio
async def test_feedback_without_retrieval_persists_null_evidence(db):
    conversation = Conversation(session_id="feedback-no-rag", user_id="owner")
    db.add(conversation)
    await db.flush()
    repo = MessageRepository(db)
    user = await repo.add_message(conversation.id, "user", "你好")
    assistant = await repo.add_message(
        conversation.id, "assistant", "你好呀。", source_user_message_id=user.id
    )

    await submit_feedback(
        FeedbackRequest(message_id=assistant.id, rating="down", visitor_id="owner"), db
    )
    row = await db.scalar(select(LowConfidenceQuestion))
    assert row.retrieved_chunks is None


@pytest.mark.asyncio
async def test_feedback_rejects_non_assistant_missing_or_cross_conversation_link(db):
    first = Conversation(session_id="feedback-owner-1", user_id="owner")
    second = Conversation(session_id="feedback-owner-2", user_id="owner")
    db.add_all([first, second])
    await db.flush()
    repo = MessageRepository(db)
    user = await repo.add_message(first.id, "user", "问题")
    unlinked = await repo.add_message(first.id, "assistant", "答复")
    wrong_link = await repo.add_message(
        second.id, "assistant", "答复", source_user_message_id=user.id
    )

    for message_id in (user.id, unlinked.id, wrong_link.id, 999999):
        with pytest.raises(HTTPException) as error:
            await submit_feedback(
                FeedbackRequest(message_id=message_id, rating="down", visitor_id="owner"), db
            )
        assert error.value.status_code in {400, 404}


@pytest.mark.asyncio
async def test_feedback_rejects_a_different_visitor_before_writing_the_question(db):
    conversation = Conversation(session_id="feedback-private", user_id="owner")
    db.add(conversation)
    await db.flush()
    repo = MessageRepository(db)
    user = await repo.add_message(conversation.id, "user", "订单什么时候到？")
    assistant = await repo.add_message(
        conversation.id, "assistant", "暂时无法确认。", source_user_message_id=user.id
    )

    with pytest.raises(HTTPException) as error:
        await submit_feedback(
            FeedbackRequest(message_id=assistant.id, rating="down", visitor_id="intruder"), db
        )

    assert error.value.status_code == 403
    assert await db.scalar(select(func.count(LowConfidenceQuestion.id))) == 0
