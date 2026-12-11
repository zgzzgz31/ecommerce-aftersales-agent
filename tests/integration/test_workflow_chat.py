"""End-to-end tests for ChatService streaming through the compiled workflow."""

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("OPENAI_API_BASE", "https://example.test/v1")
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("MODEL_NAME", "test-model")
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///test.db")

import pytest
import pytest_asyncio
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
from langchain_core.messages import ToolMessage

from app.knowledge.generation_control import KNOWLEDGE_REFUSAL, KNOWLEDGE_UNAVAILABLE
from app.knowledge.schemas import KnowledgeEvidence, KnowledgeToolResult
from app.services.history_manager import MessageHistoryManager

_ACTIVE_SERVICES = []


@pytest_asyncio.fixture(autouse=True)
async def close_workflow_services():
    yield
    while _ACTIVE_SERVICES:
        service = _ACTIVE_SERVICES.pop()
        await service.aclose()


def evidence_result():
    return KnowledgeToolResult(
        status="ok",
        canonical_query="shipping fee",
        evidence=[
            KnowledgeEvidence(
                citation=1,
                chunk_id=12,
                score=0.93,
                section_path="配送政策 > 运费说明",
                content_type="policy",
                question="邮费是多少",
                answer="订单满99元包邮。",
            )
        ],
    )


class FakeClassifier:
    def __init__(self, intent_for):
        self.intent_for = intent_for
        self.messages = []

    def classify(self, message):
        self.messages.append(message)
        return SimpleNamespace(intent=self.intent_for(message), reason="test")


class FakeRetrieval:
    def __init__(self, result=None, entered=None, release=None):
        self.result = result or evidence_result()
        self.queries = []
        self.entered = entered
        self.release = release

    async def query(self, message):
        self.queries.append(message)
        if self.entered:
            self.entered.set()
        if self.release:
            await self.release.wait()
        return self.result


class FakeModel:
    def __init__(self, answer_chunks=None, tool_sequences=None, entered=None, release=None):
        self.answer_chunks = answer_chunks or ["根据运费说明", "，订单满99元包邮[1]。"]
        self.tool_sequences = tool_sequences or {}
        self.calls = []
        self.bound_tools = None
        self.entered = entered
        self.release = release

    def bind_tools(self, tools):
        self.bound_tools = list(tools)
        return self

    async def astream(self, messages):
        self.calls.append(list(messages))
        prompt = "\n".join(str(message.content) for message in messages)
        human = next((m.content for m in reversed(messages) if isinstance(m, HumanMessage)), "")
        if human in self.tool_sequences:
            response = self.tool_sequences[human].pop(0)
            yield response
            return
        if self.entered:
            self.entered.set()
        for content in self.answer_chunks:
            yield AIMessageChunk(content=content)
            await asyncio.sleep(0)
        if self.release:
            await self.release.wait()


class FakeConversationRepository:
    ids = {}

    def __init__(self, db):
        self.db = db

    async def get_or_create(self, session_id):
        self.ids[session_id] = id(self.db)
        return SimpleNamespace(id=abs(hash(session_id)) % 10000)


class FakeMessageRepository:
    rows = []

    def __init__(self, db):
        self.db = db

    async def add_message(self, **row):
        self.rows.append({**row, "db_id": id(self.db)})
        return SimpleNamespace(id=len(self.rows))

    async def get_messages_by_conversation(self, conversation_id, limit=50):
        return [
            SimpleNamespace(role=row["role"], content=row["content"])
            for row in self.rows
            if row.get("conversation_id") == conversation_id
        ][:limit]


class FakeLowConfidenceRepository:
    rows = []

    def __init__(self, db):
        self.db = db

    async def add(self, **row):
        self.rows.append({**row, "db_id": id(self.db)})


class FakeExecutor:
    instances = []

    def __init__(self, db, registry):
        self.db = db
        self.registry = registry
        self.calls = []
        self.instances.append(self)

    async def execute_tool_call(self, tool_call, conversation_id):
        self.calls.append((tool_call, conversation_id))
        return ToolMessage(content=f"result:{tool_call['name']}", tool_call_id=tool_call["id"])


def build_service(monkeypatch, *, intents=None, retrieval=None, model=None, checkpoint_path=None):
    import app.services.chat_service as chat_module

    intents = intents or {}
    retrieval = retrieval or FakeRetrieval()
    model = model or FakeModel()
    FakeConversationRepository.ids = {}
    FakeMessageRepository.rows = []
    FakeLowConfidenceRepository.rows = []
    FakeExecutor.instances = []
    monkeypatch.setattr(chat_module, "ConversationRepository", FakeConversationRepository)
    monkeypatch.setattr(chat_module, "MessageRepository", FakeMessageRepository)
    monkeypatch.setattr(chat_module, "LowConfidenceRepository", FakeLowConfidenceRepository)
    monkeypatch.setattr(chat_module, "ToolExecutor", FakeExecutor)
    # This fixture supplies one strong evidence item. Gate calibration is
    # covered separately; don't inherit the deployment's minimum count here.
    monkeypatch.setattr(chat_module.settings, "knowledge_confidence_min_evidence_count", 1)
    monkeypatch.setattr(chat_module.settings, "langfuse_enabled", False)
    monkeypatch.setattr(chat_module.tool_registry, "get_all_tools", lambda: ["registered-tool"])

    if checkpoint_path is not None:
        monkeypatch.setattr(chat_module.settings, "workflow_checkpoint_path", str(checkpoint_path))

    service = chat_module.ChatService.__new__(chat_module.ChatService)
    service.history_manager = MessageHistoryManager()
    service.model = model
    service.model_with_tools = model.bind_tools(["registered-tool"])
    service.classifier = FakeClassifier(lambda message: intents.get(message, "order"))
    service._retrieval_factory = lambda _db: retrieval
    service._graph = None
    service._checkpointer = None
    service._graph_lock = asyncio.Lock()
    service._request_context = chat_module.ContextVar(f"test_request_{id(service)}", default=None)
    service._agent_limits = None
    _ACTIVE_SERVICES.append(service)
    return service, retrieval, model


@pytest.mark.asyncio
async def test_knowledge_routes_through_retrieval_and_streams_citations_before_chunks(monkeypatch, tmp_path):
    service, retrieval, model = build_service(
        monkeypatch, intents={"邮费咋算": "product_consultation"}, checkpoint_path=tmp_path / "state.db"
    )

    events = [event async for event in service.stream_chat("s-policy", "邮费咋算", object())]
    types = [event["type"] for event in events]

    assert retrieval.queries == ["邮费咋算"]
    assert types.index("workflow_stage") < types.index("citations") < types.index("chunk")
    assert "agent_node" in [event["stage"] for event in events if event["type"] == "workflow_stage"]
    assert next(event for event in events if event["type"] == "citations")["items"][0]["chunk_id"] == 12
    assert model.bound_tools == ["registered-tool"]


@pytest.mark.asyncio
async def test_business_route_skips_retrieval_and_forwards_agent_tool_pairs(monkeypatch, tmp_path):
    tool_sequences = {
        "查一下订单": [
            AIMessage(content="", tool_calls=[{"name": "query_order", "args": {"order_id": "A1"}, "id": "t1"}]),
            AIMessage(content="", tool_calls=[{"name": "query_logistics", "args": {"order_id": "A1"}, "id": "t2"}]),
            AIMessage(content="状态已更新。"),
        ]
    }
    model = FakeModel(tool_sequences=tool_sequences)
    service, retrieval, _ = build_service(monkeypatch, model=model, checkpoint_path=tmp_path / "state.db")
    events = [event async for event in service.stream_chat("s-order", "查一下订单", object())]

    assert retrieval.queries == []
    assert [(event["type"], event.get("tool")) for event in events if event["type"].startswith("tool_")] == [
        ("tool_call", "query_order"),
        ("tool_result", "query_order"),
        ("tool_call", "query_logistics"),
        ("tool_result", "query_logistics"),
    ]
    assert len(FakeExecutor.instances[0].calls) == 2
    assert "citations" not in [event["type"] for event in events]
    assert "chunk" in [event["type"] for event in events]


@pytest.mark.asyncio
async def test_agent_ticket_request_streams_preview_without_writing_ticket(
    monkeypatch, tmp_path
):
    tool_sequences = {
        "make ticket, ticket_type: complaint, description: broken": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_ticket",
                        "args": {"description": "需要人工处理", "ticket_type": "complaint"},
                        "id": "ticket-1",
                    }
                ],
            ),
            AIMessage(content="请先选择处理方式。"),
        ]
    }
    model = FakeModel(tool_sequences=tool_sequences)
    service, retrieval, _ = build_service(
        monkeypatch,
        intents={"make ticket, ticket_type: complaint, description: broken": "order"},
        model=model,
        checkpoint_path=tmp_path / "state.db",
    )

    events = [
        event
        async for event in service.stream_chat("s-ticket-agent", "make ticket, ticket_type: complaint, description: broken", object())
    ]

    assert retrieval.queries == []
    assert any(event["type"] == "ticket_preview" for event in events)
    assert not any(event["type"] == "action_options" for event in events)
    assert all(not instance.calls for instance in FakeExecutor.instances)


@pytest.mark.asyncio
async def test_plain_ticket_request_asks_for_type_and_description_when_model_does_not_call_tool(
    monkeypatch, tmp_path
):
    service, retrieval, _ = build_service(
        monkeypatch,
        intents={"帮我创建工单": "complaint"},
        model=FakeModel(answer_chunks=["我可以帮您处理。"]),
        checkpoint_path=tmp_path / "ticket-natural-language.db",
    )

    events = [
        event
        async for event in service.stream_chat(
            "s-ticket-natural-language", "帮我创建工单", object()
        )
    ]

    assert retrieval.queries == []
    assert not any(event["type"] == "ticket_preview" for event in events)
    text = "".join(event.get("content", "") for event in events if event["type"] == "chunk")
    assert "工单类型" in text
    assert "问题描述" in text
    assert all(not instance.calls for instance in FakeExecutor.instances)


@pytest.mark.asyncio
async def test_plain_ticket_request_with_explicit_slots_streams_preview_without_writing_ticket(
    monkeypatch, tmp_path
):
    message = "帮我创建工单，类型是售后，问题描述是商品屏幕碎了"
    service, retrieval, _ = build_service(
        monkeypatch,
        intents={message: "complaint"},
        model=FakeModel(answer_chunks=["我来帮您处理。"]),
        checkpoint_path=tmp_path / "ticket-natural-preview.db",
    )

    events = [
        event
        async for event in service.stream_chat("s-ticket-natural-preview", message, object())
    ]

    assert retrieval.queries == []
    preview = next(event for event in events if event["type"] == "ticket_preview")
    assert preview["ticket_type"] == "technical"
    assert preview["description"] == "商品屏幕碎了"
    assert all(not instance.calls for instance in FakeExecutor.instances)


@pytest.mark.asyncio
async def test_ticket_slot_follow_up_uses_plain_description_and_then_previews(
    monkeypatch, tmp_path
):
    service, _, _ = build_service(
        monkeypatch,
        intents={"帮我创建工单": "complaint", "商品屏幕碎了": "order"},
        model=FakeModel(answer_chunks=["我可以帮您处理。"]),
        checkpoint_path=tmp_path / "ticket-follow-up.db",
    )

    first = [
        event
        async for event in service.stream_chat("s-ticket-follow-up", "帮我创建工单", object())
    ]
    assert any(event["type"] == "ticket_fields" for event in first)

    second = [
        event
        async for event in service.stream_chat("s-ticket-follow-up", "商品屏幕碎了", object())
    ]
    assert not any(event["type"] == "ticket_preview" for event in second)
    text = "".join(event.get("content", "") for event in second if event["type"] == "chunk")
    assert "工单类型" in text

    third = [
        event
        async for event in service.stream_chat("s-ticket-follow-up", "售后", object())
    ]
    route_stage = next(event for event in third if event.get("stage") == "route_intent")
    assert route_stage["route"] == "business"
    preview = next(event for event in third if event["type"] == "ticket_preview")
    assert preview["ticket_type"] == "technical"
    assert preview["description"] == "商品屏幕碎了"


@pytest.mark.asyncio
async def test_unrelated_question_after_ticket_prompt_leaves_ticket_slot_flow(
    monkeypatch, tmp_path
):
    service, _, _ = build_service(
        monkeypatch,
        intents={"帮我创建工单": "complaint", "你们有没有火星物流服务？": "logistics"},
        model=FakeModel(answer_chunks=["目前没有这项物流服务信息。"]),
        checkpoint_path=tmp_path / "ticket-unrelated-question.db",
    )

    first = [
        event
        async for event in service.stream_chat("s-ticket-unrelated", "帮我创建工单", object())
    ]
    assert any(event["type"] == "ticket_fields" for event in first)

    second = [
        event
        async for event in service.stream_chat(
            "s-ticket-unrelated", "你们有没有火星物流服务？", object()
        )
    ]
    assert not any(event["type"] == "ticket_fields" for event in second)
    assert "目前没有这项物流服务信息" in "".join(event.get("content", "") for event in second)
    assert not any(
        event.get("status") == "ticket_missing_fields"
        for event in second
        if event["type"] == "workflow_stage"
    )


@pytest.mark.asyncio
async def test_agent_ticket_preview_does_not_execute_or_emit_complaint_actions(
    monkeypatch, tmp_path
):
    tool_sequences = {
        "make ticket, ticket_type: complaint, description: broken": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_ticket",
                        "args": {"description": "broken", "ticket_type": "complaint"},
                        "id": "ticket-preview-no-side-effect",
                    }
                ],
            )
        ]
    }
    service, _, _ = build_service(
        monkeypatch,
        intents={"make ticket, ticket_type: complaint, description: broken": "order"},
        model=FakeModel(tool_sequences=tool_sequences),
        checkpoint_path=tmp_path / "ticket-preview-no-side-effect.db",
    )

    events = [
        event async for event in service.stream_chat("s-ticket-no-side-effect", "make ticket, ticket_type: complaint, description: broken", object())
    ]

    assert any(event["type"] == "ticket_preview" for event in events)
    assert not any(event["type"] == "action_options" for event in events)
    assert all(not instance.calls for instance in FakeExecutor.instances)


@pytest.mark.asyncio
async def test_agent_ticket_missing_description_asks_before_preview(monkeypatch, tmp_path):
    tool_sequences = {
        "make ticket, ticket_type: complaint": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_ticket",
                        "args": {"ticket_type": "complaint"},
                        "id": "ticket-missing-description",
                    }
                ],
            )
        ]
    }
    service, _, _ = build_service(
        monkeypatch,
        intents={"make ticket, ticket_type: complaint": "order"},
        model=FakeModel(tool_sequences=tool_sequences),
        checkpoint_path=tmp_path / "ticket-missing-description.db",
    )

    events = [
        event async for event in service.stream_chat("s-ticket-missing-description", "make ticket, ticket_type: complaint", object())
    ]

    assert not any(event["type"] == "ticket_preview" for event in events)
    chunks = [event["content"] for event in events if event["type"] == "chunk"]
    assert any("\u95ee\u9898\u63cf\u8ff0" in chunk for chunk in chunks)
    fields = next(event for event in events if event["type"] == "ticket_fields")
    assert fields["missing"] == ["description"]
    assert all(not instance.calls for instance in FakeExecutor.instances)


@pytest.mark.asyncio
async def test_agent_ticket_streams_ticket_preview_without_internal_error(monkeypatch, tmp_path):
    tool_sequences = {
        "make ticket, ticket_type: complaint, description: broken": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "create_ticket",
                        "args": {"description": "broken", "ticket_type": "complaint"},
                        "id": "ticket-preview-1",
                    }
                ],
            )
        ]
    }
    service, _, _ = build_service(
        monkeypatch,
        intents={"make ticket, ticket_type: complaint, description: broken": "order"},
        model=FakeModel(tool_sequences=tool_sequences),
        checkpoint_path=tmp_path / "ticket-preview.db",
    )

    events = [
        event
        async for event in service.stream_chat("s-ticket-preview", "make ticket, ticket_type: complaint, description: broken", object())
    ]

    preview = next(event for event in events if event["type"] == "ticket_preview")
    assert preview["tool_call_id"].startswith("ticket-request-")
    assert preview["ticket_type"] == "complaint"
    assert preview["description"] == "broken"
    assert not any(event.get("error") == "InternalError" for event in events)
    assert events[-1]["type"] != "done"


@pytest.mark.asyncio
async def test_answer_chunks_cross_graph_before_agent_node_completes(monkeypatch, tmp_path):
    release = asyncio.Event()
    entered = asyncio.Event()
    model = FakeModel(entered=entered, release=release)
    service, _, _ = build_service(monkeypatch, model=model, checkpoint_path=tmp_path / "state.db")
    stream = service.stream_chat("s-stream", "hello", object())

    first = await anext(stream)
    seen = [first]
    while first["type"] != "chunk":
        first = await anext(stream)
        seen.append(first)

    assert entered.is_set()
    assert first["content"] in {"根据运费说明", "，订单满99元包邮[1]。"}
    release.set()
    seen.extend([event async for event in stream])
    assert any(event["type"] == "done" for event in seen)


@pytest.mark.asyncio
async def test_refusal_has_no_agent_and_fixed_chitchat_has_no_model_or_tool(monkeypatch, tmp_path):
    low_result = KnowledgeToolResult(status="low_confidence", canonical_query="x", reason="no_candidates")
    service, retrieval, model = build_service(
        monkeypatch,
        intents={"policy": "product_consultation", "你好": "chitchat"},
        retrieval=FakeRetrieval(low_result),
        checkpoint_path=tmp_path / "state.db",
    )

    refusal = [event async for event in service.stream_chat("s-refusal", "policy", object())]
    before = len(model.calls)
    chitchat = [event async for event in service.stream_chat("s-chat", "你好", object())]

    assert retrieval.queries == ["policy"]
    assert "agent_node" not in [event.get("stage") for event in refusal if event["type"] == "workflow_stage"]
    assert "".join(event["content"] for event in refusal if event["type"] == "chunk") == KNOWLEDGE_REFUSAL
    assert len(model.calls) == before


@pytest.mark.asyncio
async def test_self_check_refusal_is_persisted_once_with_self_check_source(monkeypatch, tmp_path):
    import app.services.chat_service as chat_module

    class Runtime:
        async def __aenter__(self):
            return object()

        async def __aexit__(self, *_):
            return None

    class Retrieval:
        def __init__(self, **_kwargs):
            pass

        async def query(self, _message):
            return evidence_result()

    monkeypatch.setattr(chat_module, "KnowledgeRuntimeClient", lambda *_args, **_kwargs: Runtime())
    monkeypatch.setattr(chat_module, "RetrievalService", Retrieval)
    service, _, _ = build_service(
        monkeypatch,
        intents={"当天到账吗": "product_consultation"},
        checkpoint_path=tmp_path / "state.db",
    )
    class SelfCheckModel:
        async def ainvoke(self, _messages):
            return AIMessage(content='{"useful": false, "reason": "evidence does not support the claim"}')

    service.self_check_model = SelfCheckModel()
    service._retrieval_factory = None

    events = [event async for event in service.stream_chat("s-self-check", "当天到账吗", object())]

    assert "".join(event["content"] for event in events if event["type"] == "chunk") == KNOWLEDGE_REFUSAL
    assert len(FakeLowConfidenceRepository.rows) == 1
    assert FakeLowConfidenceRepository.rows[0]["source"] == "self_check"


@pytest.mark.asyncio
async def test_unavailable_retrieval_returns_unavailable_without_persistence_or_agent(monkeypatch, tmp_path):
    unavailable = KnowledgeToolResult(
        status="unavailable",
        canonical_query="policy",
        reason="knowledge_runtime_unavailable",
    )
    service, retrieval, model = build_service(
        monkeypatch,
        intents={"政策": "product_consultation"},
        retrieval=FakeRetrieval(unavailable),
        checkpoint_path=tmp_path / "state.db",
    )

    events = [event async for event in service.stream_chat("s-unavailable", "政策", object())]
    stages = [event.get("stage") for event in events if event["type"] == "workflow_stage"]

    assert retrieval.queries == ["政策"]
    assert "".join(event["content"] for event in events if event["type"] == "chunk") == KNOWLEDGE_UNAVAILABLE
    assert FakeLowConfidenceRepository.rows == []
    assert "agent_node" not in stages
    assert model.calls == []


@pytest.mark.asyncio
async def test_graph_is_reused_with_session_thread_id_and_persists_one_turn_pair(monkeypatch, tmp_path):
    service, _, _ = build_service(monkeypatch, intents={"邮费": "product_consultation"}, checkpoint_path=tmp_path / "state.db")
    service._retrieval_factory = lambda _db: FakeRetrieval()
    first_db = object()
    events = [event async for event in service.stream_chat("thread-7", "邮费", first_db)]
    graph = service._graph

    second_events = [event async for event in service.stream_chat("thread-7", "邮费", object())]
    assert service._graph is graph
    assert [row["role"] for row in FakeMessageRepository.rows if row["db_id"] == id(first_db)] == ["user", "assistant"]
    assert events[-1]["type"] == "done"
    assert second_events[-1]["type"] == "done"


@pytest.mark.asyncio
async def test_fresh_service_restores_database_history_for_reference_resolution(monkeypatch, tmp_path):
    service, _, _ = build_service(
        monkeypatch,
        intents={"订单 ORD001 能退款吗": "refund_return"},
        checkpoint_path=tmp_path / "restore-history.db",
    )

    class Understanding:
        async def understand(self, message, history):
            assert any("订单 ORD001 的物流到哪了" in str(item.content) for item in history)
            return SimpleNamespace(
                resolved_message="订单 ORD001 能退款吗",
                rewritten_query="订单 ORD001 能退款吗",
                needs_context=True,
            )

    service.understanding_service = Understanding()
    conversation_id = abs(hash("restart-reference")) % 10000
    FakeMessageRepository.rows = [
        {
            "conversation_id": conversation_id,
            "role": "user",
            "content": "订单 ORD001 的物流到哪了",
        },
        {
            "conversation_id": conversation_id,
            "role": "assistant",
            "content": "订单 ORD001 正在运输中",
        },
    ]

    events = [
        event
        async for event in service.stream_chat(
            "restart-reference", "这个能退吗", object()
        )
    ]

    stages = [event for event in events if event["type"] == "workflow_stage"]
    assert any(event.get("stage") == "refund_order_lookup" for event in stages)
    assert not any(event["type"] == "order_options" for event in events)


@pytest.mark.asyncio
async def test_concurrent_requests_keep_db_executor_and_retrieval_context_isolated(monkeypatch, tmp_path):
    entered_a, entered_b = asyncio.Event(), asyncio.Event()
    release = asyncio.Event()

    class PerDbRetrieval(FakeRetrieval):
        def __init__(self, db):
            super().__init__(entered=entered_a if db.tag == "a" else entered_b, release=release)
            self.db = db

    service, _, _ = build_service(
        monkeypatch,
        intents={"policy-a": "product_consultation", "policy-b": "product_consultation"},
        checkpoint_path=tmp_path / "state.db",
    )
    service._retrieval_factory = lambda db: PerDbRetrieval(db)
    db_a, db_b = SimpleNamespace(tag="a"), SimpleNamespace(tag="b")
    task_a = asyncio.create_task(_consume(service.stream_chat("session-a", "policy-a", db_a)))
    task_b = asyncio.create_task(_consume(service.stream_chat("session-b", "policy-b", db_b)))
    await asyncio.gather(entered_a.wait(), entered_b.wait())
    release.set()
    events_a, events_b = await asyncio.gather(task_a, task_b)

    assert {row["db_id"] for row in FakeMessageRepository.rows if row["role"] == "user"} == {id(db_a), id(db_b)}
    assert {id(instance.db) for instance in FakeExecutor.instances} == {id(db_a), id(db_b)}
    assert len([event for event in events_a if event["type"] == "citations"]) == 1
    assert len([event for event in events_b if event["type"] == "citations"]) == 1


@pytest.mark.asyncio
async def test_refund_order_selection_resumes_checkpoint_and_exposes_order_context(
    monkeypatch, tmp_path
):
    service, retrieval, model = build_service(
        monkeypatch,
        intents={"我买的耳机坏了，想申请退款": "refund_return", "如果符合条件，我想申请退款。": "refund_return"},
        checkpoint_path=tmp_path / "resume.db",
    )

    first_events = [
        event
        async for event in service.stream_chat(
            "refund-resume", "我买的耳机坏了，想申请退款", object()
        )
    ]
    config = {"configurable": {"thread_id": "refund-resume"}}
    saved = await service._graph.aget_state(config)
    assert saved.values["pending_slot"] == "order_id"
    assert saved.values["pending_business_message"] == "我买的耳机坏了，想申请退款"
    assert any(event["type"] == "order_options" for event in first_events)

    resumed = [
        event
        async for event in service.stream_chat(
            "refund-resume", "", object(), order_id="ORD001"
        )
    ]

    stages = [event["stage"] for event in resumed if event["type"] == "workflow_stage"]
    expected = [
        "refund_order_lookup",
        "refund_query_expansion",
        "refund_policy_retrieval",
        "confidence_gate",
        "agent_node",
    ]
    start = stages.index(expected[0])
    assert stages[start : start + len(expected)] == expected
    assert retrieval.queries == ["我买的耳机坏了，想申请退款"]
    prompt = "\n".join(str(message.content) for message in model.calls[-1])
    assert "ORD001" in prompt
    assert "无线耳机" in prompt
    assert "运输中" in prompt
    assert "299" in prompt
    assert "未执行任何退款申请" in prompt

    next_events = [event async for event in service.stream_chat(
        "refund-resume", "如果符合条件，我想申请退款。", object()
    )]
    assert not any(event["type"] == "order_options" for event in next_events)
    snapshot = await service._graph.aget_state(config)
    assert snapshot.values["selected_order_id"] == "ORD001"


@pytest.mark.asyncio
async def test_refund_eligibility_cannot_query_progress_of_an_unrequested_application(monkeypatch, tmp_path):
    import app.services.chat_service as chat_module
    message = "订单 ORD002 能退吗"
    service, _, model = build_service(monkeypatch, intents={message: "refund_return"}, checkpoint_path=tmp_path / "eligibility.db")
    monkeypatch.setattr(chat_module.tool_registry, "get_all_tools", lambda: [
        SimpleNamespace(name="query_order"), SimpleNamespace(name="query_return_progress")
    ])
    events = [event async for event in service.stream_chat("eligibility", message, object())]
    assert not any(event.get("type") == "error" for event in events)
    assert [tool.name for tool in model.bound_tools] == ["query_order"]
    assert any(event.get("content") for event in events if event.get("type") == "chunk")


@pytest.mark.asyncio
async def test_refund_cannot_use_create_ticket_as_a_return_submission_tool(monkeypatch,tmp_path):
    import app.services.chat_service as chat_module
    message='订单 ORD002 直接帮我退货'
    service,_,model=build_service(monkeypatch,intents={message:'refund_return'},checkpoint_path=tmp_path/'refund-tools.db')
    monkeypatch.setattr(chat_module.tool_registry,'get_all_tools',lambda:[
        SimpleNamespace(name='query_order'),SimpleNamespace(name='query_return_progress'),SimpleNamespace(name='create_ticket')])
    events=[event async for event in service.stream_chat('refund-tools',message,object())]
    assert not any(event.get('type')=='error' for event in events)
    assert [tool.name for tool in model.bound_tools]==['query_order']
    assert not any(event.get('type')=='ticket_preview' for event in events)


@pytest.mark.asyncio
async def test_general_return_faq_after_old_order_does_not_leak_business_state(monkeypatch,tmp_path):
    import app.services.chat_service as chat_module
    query='如何申请退货'
    service,retrieval,model=build_service(monkeypatch,intents={query:'refund_return'},checkpoint_path=tmp_path/'generic-return.db')
    graph=await service._ensure_graph()
    config={'configurable':{'thread_id':'faq-after-order'}}
    await graph.aupdate_state(config,{'selected_order_id':'ORD002','messages':[
        HumanMessage(content='帮我退货订单ORD002'),AIMessage(content='旧申请编号RT-OLD-SECRET')]})
    FakeMessageRepository.rows=[{'conversation_id':1,'role':'user','content':'帮我退货订单ORD002'},
                                {'conversation_id':1,'role':'assistant','content':'旧申请编号RT-OLD-SECRET'}]
    events=[event async for event in service.stream_chat('faq-after-order',query,object())]
    assert not any(event.get('type')=='error' for event in events)
    assert not any(event.get('type') in {'order_options','return_form','ticket_preview'} for event in events)
    assert any(event.get('stage')=='knowledge_retrieval' for event in events)
    assert retrieval.queries==[query]
    sent='\n'.join(str(m.content) for m in model.calls[-1])
    assert 'RT-OLD-SECRET' not in sent and 'ORD002' not in sent
    saved=(await graph.aget_state(config)).values
    assert saved['selected_order_id']=='ORD002'


@pytest.mark.asyncio
@pytest.mark.parametrize('knowledge_answer',[
    '在订单详情的售后服务页选择退货退款，填写原因并提交，审核通过后按给定地址寄回。',
    '在会员中心的售后登记页填申请，收到受理通知后，凭寄回凭证查询进度。',
])
async def test_return_howto_uses_retrieved_procedure_without_chat_card_override(monkeypatch,tmp_path,knowledge_answer):
    query='如何申请退货？'
    result=KnowledgeToolResult(status='ok',canonical_query=query,evidence=[KnowledgeEvidence(
        citation=1,chunk_id=16,score=.99,section_path='人工审核知识 > 退货',content_type='review_qa',
        question=query,answer=knowledge_answer)])
    service,retrieval,model=build_service(monkeypatch,intents={query:'refund_return'},
        retrieval=FakeRetrieval(result),checkpoint_path=tmp_path/'knowledge-procedure.db')
    events=[e async for e in service.stream_chat('knowledge-procedure',query,object())]
    assert not any(e.get('type')=='error' for e in events)
    assert retrieval.queries==[query]
    assert any(e.get('stage')=='knowledge_retrieval' for e in events)
    sent='\n'.join(str(m.content) for m in model.calls[-1])
    assert knowledge_answer in sent
    assert '用户说“我想申请退货”→' not in sent
    assert '用三到四个简短步骤说明上述当前可执行方式' not in sent
    assert not any(e.get('type') in {'order_options','return_form','ticket_preview'} for e in events)
    citations=[item for e in events if e.get('type')=='citations' for item in e['items']]
    assert any(item['chunk_id']==16 for item in citations)


@pytest.mark.asyncio
async def test_invalid_order_selection_leaves_checkpoint_and_skips_agent_and_retrieval(
    monkeypatch, tmp_path
):
    service, retrieval, model = build_service(
        monkeypatch,
        intents={"申请退款": "refund_return"},
        checkpoint_path=tmp_path / "invalid-resume.db",
    )
    first_events = [
        event async for event in service.stream_chat("refund-invalid", "申请退款", object())
    ]
    before = await service._graph.aget_state(
        {"configurable": {"thread_id": "refund-invalid"}}
    )

    invalid_events = [
        event
        async for event in service.stream_chat(
            "refund-invalid", "", object(), order_id="ORD999"
        )
    ]
    after = await service._graph.aget_state(
        {"configurable": {"thread_id": "refund-invalid"}}
    )

    assert any(event["type"] == "error" for event in invalid_events)
    assert before.values == after.values
    assert retrieval.queries == []
    assert model.calls == []


@pytest.mark.asyncio
async def test_unknown_session_order_selection_does_not_create_conversation_or_checkpoint(
    monkeypatch, tmp_path
):
    service, _, _ = build_service(monkeypatch, checkpoint_path=tmp_path / "unknown.db")

    class MissingDb:
        async def execute(self, _statement):
            return SimpleNamespace(scalar_one_or_none=lambda: None)

    async def fail_get_or_create(_session_id):
        raise AssertionError("unknown selection must not create a conversation")

    monkeypatch.setattr(
        "app.services.chat_service.ConversationRepository.get_or_create",
        fail_get_or_create,
    )

    events = [
        event
        async for event in service.stream_chat(
            "unknown-session", "", MissingDb(), order_id="ORD001"
        )
    ]

    assert events == [
        {
            "type": "error",
            "error": "ConversationNotFound",
            "message": "Conversation not found",
        }
    ]
    assert service._graph is None


@pytest.mark.asyncio
async def test_production_graph_dependencies_include_understanding_and_expansion(
    monkeypatch, tmp_path
):
    import app.services.chat_service as chat_module

    captured = {}

    class FakeCheckpointer:
        async def aclose(self):
            pass

    expected_understanding = object()
    expected_expansion = object()

    async def create_saver(_path):
        return FakeCheckpointer()

    def build_graph(dependencies, checkpointer):
        captured["dependencies"] = dependencies
        captured["checkpointer"] = checkpointer
        return object()

    monkeypatch.setattr(chat_module, "create_checkpointer", create_saver)
    monkeypatch.setattr(chat_module, "build_workflow_graph", build_graph)
    service, _, _ = build_service(monkeypatch, checkpoint_path=tmp_path / "deps.db")
    service.understanding_service = expected_understanding
    service.expansion_service = expected_expansion

    await service._ensure_graph()

    assert captured["dependencies"].understanding_service is expected_understanding
    assert captured["dependencies"].expansion_service is expected_expansion


async def _consume(iterator):
    return [event async for event in iterator]
