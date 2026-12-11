from __future__ import annotations

from types import SimpleNamespace

import pytest
from app.services.context_types import ContextProjection


@pytest.mark.asyncio
async def test_stream_chat_refreshes_registry_before_binding_tools(monkeypatch):
    import app.services.chat_service as chat_module
    from app.services.chat_service import ChatService
    from app.tools.registry import ToolRegistry
    from app.tools.spec import ToolSpec

    events = []

    class Manager:
        server_configs = {"logistics": {}}

        async def refresh(self, registry):
            events.append("refresh")
            tool = SimpleNamespace(name="turn_tool")
            registry.register(
                ToolSpec(
                    "turn_tool", "turn tool", {}, "mcp", "logistics", "read", tool
                ),
                replace_source=True,
            )

    class Model:
        def bind_tools(self, tools):
            names = [getattr(tool, "name", tool) for tool in tools]
            events.append(("bind", names))
            self.bound_names = names
            return self

    class Graph:
        async def aget_state(self, _config):
            return SimpleNamespace(values={})

        async def astream(self, *_args, **_kwargs):
            assert service.model_with_tools.bound_names == ["turn_tool"]
            yield {"type": "custom", "data": {"kind": "answer_chunk", "content": "ok"}}

    registry = ToolRegistry()
    monkeypatch.setattr(chat_module, "tool_registry", registry)
    service = ChatService.__new__(ChatService)
    service.mcp_tool_manager = Manager()
    service.model = Model()
    service.history_manager = SimpleNamespace(
        get_session_history=lambda _sid: SimpleNamespace(
            messages=[], add_user_message=lambda _value: None, add_ai_message=lambda _value: None
        )
    )
    service._request_context = chat_module.ContextVar("mcp_test_context", default=None)
    async def build_context_projection(**_kwargs):
        return ContextProjection(
            history_ctx=[], model_ctx=[], summary_upto_msg_id=None, layer1_from_msg_id=None,
            history_tokens=0, layer1_tokens=0, layer2_tokens=0,
        )

    service._build_context_projection = build_context_projection
    service._ensure_graph = lambda: _async_value(Graph())
    async def get_or_create(_sid):
        return SimpleNamespace(id=1, summary_upto_msg_id=None, layer1_from_msg_id=None)

    async def add_message(**_kwargs):
        return SimpleNamespace(id=1)

    async def get_messages(*_args, **_kwargs):
        return []

    monkeypatch.setattr(chat_module, "ConversationRepository", lambda _db: SimpleNamespace(get_or_create=get_or_create))
    monkeypatch.setattr(chat_module, "MessageRepository", lambda _db: SimpleNamespace(
        add_message=add_message, get_messages_by_conversation=get_messages,
        get_all_messages_by_conversation=get_messages,
    ))
    monkeypatch.setattr(chat_module, "LowConfidenceRepository", lambda _db: SimpleNamespace())
    monkeypatch.setattr(chat_module, "get_demo_order", lambda _order_id: None)
    events_seen = [event async for event in service.stream_chat("session", "hello", object())]

    assert events == [
        "refresh", ("bind", ["turn_tool"]),
    ]
    assert [event["type"] for event in events_seen] == ["chunk", "done"]


async def _async_value(value):
    return value


@pytest.mark.asyncio
async def test_refresh_skips_binding_when_no_mcp_servers(monkeypatch):
    from app.services.chat_service import ChatService

    service = ChatService.__new__(ChatService)
    service.model = SimpleNamespace(bind_tools=lambda _tools: pytest.fail("unexpected bind"))
    service.mcp_tool_manager = SimpleNamespace(server_configs={})
    await service._refresh_mcp_tools()
