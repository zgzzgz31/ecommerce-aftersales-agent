"""Incremental dialogue selection and atomic staging behavior."""

import json
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.knowledge.dialogue_mining import DialogueMiner
from app.knowledge.schemas import ExtractedQa
from app.models.db_models import (
    Conversation,
    KnowledgeJobCheckpoint,
    Message,
    QaExtractionStaging,
)
from app.repositories.dialogue_mining_repo import DialogueMiningRepository


@pytest_asyncio.fixture
async def engine():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture
async def session_factory(engine):
    return async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


@pytest.fixture
def extractor():
    return SimpleNamespace(extract=AsyncMock())


async def seed_closed_dialogue(session_factory, session_id="closed-dialogue"):
    old = datetime.utcnow() - timedelta(hours=1)
    async with session_factory.begin() as session:
        conversation = Conversation(
            session_id=session_id,
            status="closed",
            created_at=old,
            updated_at=old,
        )
        session.add(conversation)
        await session.flush()
        session.add_all(
            [
                Message(
                    conversation_id=conversation.id,
                    role="user",
                    content="邮费是多少？",
                    created_at=old,
                ),
                Message(
                    conversation_id=conversation.id,
                    role="assistant",
                    content="订单满99元包邮，否则运费8元。",
                    created_at=old,
                ),
            ]
        )
        await session.flush()
        conversation_id = conversation.id
        last_assistant_id = await session.scalar(
            select(Message.id)
            .where(
                Message.conversation_id == conversation.id,
                Message.role == "assistant",
            )
            .order_by(Message.id.desc())
            .limit(1)
        )
    return conversation_id, last_assistant_id


async def seed_old_active_and_tool_dialogues(session_factory):
    old = datetime.utcnow() - timedelta(hours=1)
    recent = datetime.utcnow() + timedelta(minutes=1)
    tool_secret = "SECRET-TOOL-TRACE"
    async with session_factory.begin() as session:
        old_conversation = Conversation(
            session_id="old", status="closed", created_at=old, updated_at=old
        )
        active_conversation = Conversation(
            session_id="active", status="active", created_at=recent, updated_at=recent
        )
        incomplete = Conversation(
            session_id="incomplete", status="closed", created_at=old, updated_at=old
        )
        session.add_all([old_conversation, active_conversation, incomplete])
        await session.flush()
        old_messages = [
            Message(
                conversation_id=old_conversation.id,
                role="user",
                content="现货",
                created_at=old,
            ),
            Message(
                conversation_id=old_conversation.id,
                role="user",
                content="多久发货？",
                created_at=old,
            ),
            Message(
                conversation_id=old_conversation.id,
                role="tool",
                content=tool_secret,
                created_at=old,
            ),
            Message(
                conversation_id=old_conversation.id,
                role="assistant",
                content="现货订单通常在付款后48小时内发货。",
                created_at=old,
            ),
        ]
        active_messages = [
            Message(
                conversation_id=active_conversation.id,
                role="user",
                content="在线问题",
                created_at=recent,
            ),
            Message(
                conversation_id=active_conversation.id,
                role="assistant",
                content="在线回答",
                created_at=recent,
            ),
        ]
        session.add_all(
            old_messages
            + active_messages
            + [
                Message(
                    conversation_id=incomplete.id,
                    role="user",
                    content="尚未回复",
                    created_at=old,
                )
            ]
        )
        await session.flush()
        old_assistant_id = old_messages[-1].id
        active_assistant_id = active_messages[-1].id
    return old_assistant_id, active_assistant_id, tool_secret


@pytest.mark.asyncio
async def test_staging_and_conversation_cursor_advance_atomically(session_factory, extractor):
    """Splitting staging from its cursor commit could skip knowledge after a partial failure."""
    conversation_id, last_assistant_id = await seed_closed_dialogue(session_factory)
    extractor.extract.return_value = [
        ExtractedQa(
            source_ref=str(conversation_id),
            category="配送服务",
            question="邮费是多少？",
            answer="订单满99元包邮，否则运费8元。",
        )
    ]

    stats = await DialogueMiner(session_factory, extractor, batch_size=20).mine(
        cutoff=datetime.utcnow(), batch_no="batch-1"
    )

    async with session_factory() as session:
        staged = (await session.execute(select(QaExtractionStaging))).scalars().all()
        checkpoint = await session.get(
            KnowledgeJobCheckpoint, ("mine-dialogues", str(conversation_id))
        )
    assert stats.conversations == 1
    assert stats.staged == 1
    assert len(staged) == 1
    assert staged[0].batch_no == "batch-1"
    assert checkpoint.cursor_value == last_assistant_id


@pytest.mark.asyncio
async def test_only_inactive_complete_non_tool_turns_are_extracted(session_factory, extractor):
    """Selecting recent, incomplete, or tool content would leak non-dialogue traces to extraction."""
    old_id, _, tool_secret = await seed_old_active_and_tool_dialogues(session_factory)
    extractor.extract.return_value = []

    await DialogueMiner(session_factory, extractor, batch_size=20).mine(
        datetime.utcnow(), "batch-2"
    )

    extractor.extract.assert_awaited_once()
    transcripts = extractor.extract.await_args.args[0]
    turns = [turn for item in transcripts for turn in item.turns]
    assert [turn.assistant_message_id for turn in turns] == [old_id]
    assert turns[0].question == "现货\n多久发货？"
    assert tool_secret not in json.dumps(
        [item.model_dump() for item in transcripts], ensure_ascii=False
    )


@pytest.mark.asyncio
async def test_staging_failure_does_not_advance_cursor(session_factory, extractor, monkeypatch):
    """A staging error must roll back the cursor written in the same transaction."""
    conversation_id, _ = await seed_closed_dialogue(session_factory)
    extractor.extract.return_value = [
        ExtractedQa(
            source_ref=str(conversation_id),
            category="配送服务",
            question="邮费是多少？",
            answer="订单满99元包邮，否则运费8元。",
        )
    ]
    monkeypatch.setattr(
        DialogueMiningRepository,
        "add_staging",
        AsyncMock(side_effect=RuntimeError("staging failed")),
    )

    with pytest.raises(RuntimeError, match="staging failed"):
        await DialogueMiner(session_factory, extractor, batch_size=20).mine(
            datetime.utcnow(), "batch-3"
        )

    async with session_factory() as session:
        assert await session.get(
            KnowledgeJobCheckpoint, ("mine-dialogues", str(conversation_id))
        ) is None
        assert (await session.execute(select(QaExtractionStaging))).scalars().all() == []


@pytest.mark.asyncio
async def test_checkpoint_makes_subsequent_run_incremental(session_factory, extractor):
    """Ignoring the per-conversation cursor would repeatedly send completed turns to the LLM."""
    await seed_closed_dialogue(session_factory)
    extractor.extract.return_value = []
    miner = DialogueMiner(session_factory, extractor, batch_size=20)

    first = await miner.mine(datetime.utcnow(), "batch-4")
    second = await miner.mine(datetime.utcnow(), "batch-5")

    assert first.conversations == 1
    assert second.conversations == 0
    extractor.extract.assert_awaited_once()


@pytest.mark.asyncio
async def test_batch_size_limits_transcripts_sent_in_one_call(session_factory, extractor):
    """Dropping the selection limit could exceed the configured LLM batch size."""
    await seed_closed_dialogue(session_factory)
    async with session_factory.begin() as session:
        old = datetime.utcnow() - timedelta(hours=1)
        second = Conversation(
            session_id="second-closed",
            status="closed",
            created_at=old,
            updated_at=old,
        )
        session.add(second)
        await session.flush()
        session.add_all(
            [
                Message(
                    conversation_id=second.id,
                    role="user",
                    content="如何退货？",
                    created_at=old,
                ),
                Message(
                    conversation_id=second.id,
                    role="assistant",
                    content="7天内申请。",
                    created_at=old,
                ),
            ]
        )
    extractor.extract.return_value = []

    stats = await DialogueMiner(session_factory, extractor, batch_size=1).mine(
        datetime.utcnow(), "batch-6"
    )

    assert stats.conversations == 1
    assert len(extractor.extract.await_args.args[0]) == 1


@pytest.mark.asyncio
async def test_next_batch_skips_checkpointed_conversations(session_factory, extractor):
    """Checkpointed low IDs must not consume the limit and starve later conversations."""
    await seed_closed_dialogue(session_factory, "first-closed")
    await seed_closed_dialogue(session_factory, "second-closed")
    extractor.extract.return_value = []
    miner = DialogueMiner(session_factory, extractor, batch_size=1)

    first = await miner.mine(datetime.utcnow(), "batch-7")
    second = await miner.mine(datetime.utcnow(), "batch-8")

    assert first.conversations == 1
    assert second.conversations == 1
    assert extractor.extract.await_count == 2
    assert (
        extractor.extract.await_args_list[0].args[0][0].source_ref
        != extractor.extract.await_args_list[1].args[0][0].source_ref
    )


@pytest.mark.asyncio
async def test_assistant_only_conversation_does_not_consume_batch_limit(session_factory, extractor):
    """An assistant-only history must not starve a later complete user-assistant conversation."""
    old = datetime.utcnow() - timedelta(hours=1)
    async with session_factory.begin() as session:
        assistant_only = Conversation(
            session_id="assistant-only",
            status="closed",
            created_at=old,
            updated_at=old,
        )
        complete = Conversation(
            session_id="complete-after-assistant-only",
            status="closed",
            created_at=old,
            updated_at=old,
        )
        session.add_all([assistant_only, complete])
        await session.flush()
        session.add_all(
            [
                Message(
                    conversation_id=assistant_only.id,
                    role="assistant",
                    content="孤立回答",
                    created_at=old,
                ),
                Message(
                    conversation_id=complete.id,
                    role="user",
                    content="完整问题",
                    created_at=old,
                ),
                Message(
                    conversation_id=complete.id,
                    role="assistant",
                    content="完整回答",
                    created_at=old,
                ),
            ]
        )
    extractor.extract.return_value = []

    stats = await DialogueMiner(session_factory, extractor, batch_size=1).mine(
        datetime.utcnow(), "batch-assistant-only"
    )

    assert stats.conversations == 1
    assert extractor.extract.await_args.args[0][0].turns[0].question == "完整问题"
