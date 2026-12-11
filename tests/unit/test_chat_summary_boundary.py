from types import SimpleNamespace

import pytest


@pytest.mark.asyncio
async def test_summary_boundary_starts_and_advances_when_history_grows(monkeypatch):
    import app.services.chat_service as chat_module

    rows = [
        SimpleNamespace(id=index, role=role, content=f"message {index}")
        for index in range(1, 17)
        for role in (["user"] if index % 2 else ["assistant"])
    ]

    class Messages:
        def __init__(self, _db):
            pass

        async def get_all_messages_by_conversation(self, _conversation_id):
            return list(rows)

    monkeypatch.setattr(chat_module, "MessageRepository", Messages)
    monkeypatch.setattr(chat_module, "get_system_message", lambda: "system")
    monkeypatch.setattr(chat_module.settings, "model_context_window", 60)
    monkeypatch.setattr(chat_module.settings, "max_output_tokens", 1)
    monkeypatch.setattr(chat_module.settings, "context_safety_margin", 0)
    monkeypatch.setattr(chat_module.settings, "workflow_max_agent_tokens", 0)
    monkeypatch.setattr(chat_module.settings, "summary_layer1_ratio", 0.7)

    service = chat_module.ChatService.__new__(chat_module.ChatService)
    conversation = SimpleNamespace(
        id=7,
        summary=None,
        summary_upto_msg_id=None,
        layer1_from_msg_id=None,
    )

    async def run_once():
        async def flush():
            return None

        db = SimpleNamespace(flush=flush)
        return await service._load_pending_summary(conversation, db)

    first = await run_once()
    assert first is not None
    first_boundary = conversation.layer1_from_msg_id
    assert first_boundary is not None
    assert first[2] == first_boundary

    conversation.summary_upto_msg_id = first_boundary
    rows.extend(
        SimpleNamespace(id=index, role=role, content=f"message {index}")
        for index in range(17, 33)
        for role in (["user"] if index % 2 else ["assistant"])
    )
    second = await run_once()

    assert second is not None
    assert conversation.layer1_from_msg_id > first_boundary
    assert second[1] > first_boundary
    assert second[2] == conversation.layer1_from_msg_id


@pytest.mark.asyncio
async def test_empty_summary_boundary_is_recomputed_until_history_exceeds_window(monkeypatch):
    import app.services.chat_service as chat_module

    rows = [
        SimpleNamespace(id=index, role=role, content=f"message {index}")
        for index in range(1, 17)
        for role in (["user"] if index % 2 else ["assistant"])
    ]

    class Messages:
        def __init__(self, _db):
            pass

        async def get_all_messages_by_conversation(self, _conversation_id):
            return list(rows)

    monkeypatch.setattr(chat_module, "MessageRepository", Messages)
    monkeypatch.setattr(chat_module, "get_system_message", lambda: "system")
    monkeypatch.setattr(chat_module.settings, "model_context_window", 1000)
    monkeypatch.setattr(chat_module.settings, "max_output_tokens", 1)
    monkeypatch.setattr(chat_module.settings, "context_safety_margin", 0)
    monkeypatch.setattr(chat_module.settings, "workflow_max_agent_tokens", 0)
    monkeypatch.setattr(chat_module.settings, "summary_layer1_ratio", 0.7)

    service = chat_module.ChatService.__new__(chat_module.ChatService)
    conversation = SimpleNamespace(
        id=8,
        summary=None,
        summary_upto_msg_id=None,
        layer1_from_msg_id=None,
    )

    async def run_once():
        async def flush():
            return None

        return await service._load_pending_summary(conversation, SimpleNamespace(flush=flush))

    assert await run_once() is None
    assert conversation.layer1_from_msg_id == 0

    rows.extend(
        SimpleNamespace(id=index, role=role, content=f"message {index}")
        for index in range(17, 217)
        for role in (["user"] if index % 2 else ["assistant"])
    )
    batch = await run_once()

    assert batch is not None
    assert conversation.layer1_from_msg_id > 0
