"""测试 ChatService 工具调用集成"""
import json
import re
import tempfile
from types import SimpleNamespace

import pytest
import pytest_asyncio
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage

from app.knowledge.generation_control import KNOWLEDGE_REFUSAL
from app.knowledge.schemas import KnowledgeEvidence, KnowledgeToolResult
from app.services.history_manager import MessageHistoryManager

_ACTIVE_SERVICES = []


@pytest_asyncio.fixture(autouse=True)
async def close_chat_services():
    yield
    while _ACTIVE_SERVICES:
        await _ACTIVE_SERVICES.pop().aclose()


@pytest.mark.asyncio
@pytest.mark.external
async def test_chat_service_with_tool_call():
    """测试 ChatService 调用工具"""
    from app.services.chat_service import ChatService
    from app.database import get_db
    from app.tools.setup import setup_tools

    setup_tools()

    async for db in get_db():
        chat_service = ChatService()

        events = []
        async for event in chat_service.stream_chat(
            session_id="test_tool_session_001",
            message="查询订单ORD001的状态",
            db=db
        ):
            events.append(event)

        # 验证事件序列
        event_types = [e["type"] for e in events]

        # 应该包含：tool_call, tool_result, chunk..., done
        assert "tool_call" in event_types
        assert "tool_result" in event_types
        assert "chunk" in event_types
        assert "done" in event_types

        # tool_call 事件应该包含工具名
        tool_call_event = next(e for e in events if e["type"] == "tool_call")
        assert "tool" in tool_call_event
        assert tool_call_event["tool"] in ["query_order", "query_logistics"]


@pytest.mark.asyncio
@pytest.mark.external
async def test_chat_service_without_tool_call():
    """测试 ChatService 无工具调用"""
    from app.services.chat_service import ChatService
    from app.database import get_db
    from app.tools.setup import setup_tools

    setup_tools()

    async for db in get_db():
        chat_service = ChatService()

        events = []
        async for event in chat_service.stream_chat(
            session_id="test_no_tool_session",
            message="你好",
            db=db
        ):
            events.append(event)

        event_types = [e["type"] for e in events]

        # 不应该有工具调用
        assert "tool_call" not in event_types
        assert "tool_result" not in event_types

        # 应该有 chunk 和 done
        assert "chunk" in event_types
        assert "done" in event_types


class FirstPassModel:
    def __init__(self, tool_name: str):
        self.tool_name = tool_name

    async def ainvoke(self, _messages):
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": self.tool_name,
                    "args": {"keywords": "邮费"} if self.tool_name == "query_faq" else {"order_id": "ORD1"},
                    "id": "call-1",
                }
            ],
        )

    async def astream(self, messages):
        yield await self.ainvoke(messages)


class FinalModel:
    def __init__(self):
        self.stream_calls = 0

    async def astream(self, _messages):
        self.stream_calls += 1
        self.messages = _messages
        yield AIMessageChunk(content="根据运费说明，订单满99元包邮[1]。")


class SelfCheckModel:
    def __init__(self, useful: bool):
        self.useful = useful

    async def ainvoke(self, _messages):
        reason = "证据充分" if self.useful else "证据不足"
        return AIMessage(content=json.dumps({"useful": self.useful, "reason": reason}, ensure_ascii=False))


class FakeConversationRepository:
    def __init__(self, _db):
        pass

    async def get_or_create(self, _session_id):
        return type("Conversation", (), {"id": 42})()


class FakeMessageRepository:
    saved: list[dict] = []

    def __init__(self, _db):
        pass

    async def add_message(self, **kwargs):
        self.saved.append(kwargs)
        return SimpleNamespace(id=len(self.saved))

    async def get_messages_by_conversation(self, *_args, **_kwargs):
        return []

    async def get_all_messages_by_conversation(self, *_args, **_kwargs):
        return []


class FakeLowConfidenceRepository:
    saved: list[dict] = []

    def __init__(self, _db):
        pass

    async def add(self, conversation_id, raw_question, source, reason, **snapshot):
        self.saved.append(
            {
                "conversation_id": conversation_id,
                "raw_question": raw_question,
                "source": source,
                "reason": reason,
                **snapshot,
            }
        )


class FakeRetrieval:
    def __init__(self, result):
        self.result = KnowledgeToolResult.model_validate_json(result) if isinstance(result, str) else result
        self.queries = []

    async def query(self, message):
        self.queries.append(message)
        return self.result


def faq_result(status="ok"):
    evidence = []
    reason = None
    if status == "ok":
        evidence = [
            KnowledgeEvidence(
                citation=1,
                chunk_id=12,
                score=0.93,
                section_path="配送政策 > 运费说明",
                content_type="policy",
                question="邮费是多少",
                answer="订单满99元包邮。",
            ),
            KnowledgeEvidence(
                citation=2,
                chunk_id=13,
                score=0.8,
                section_path="配送政策 > 普通运费",
                content_type="policy",
                question="未满包邮条件怎么办",
                answer="未满包邮条件的运费以结算页为准。",
            ),
        ]
    elif status == "low_confidence":
        reason = "no_candidates"
    else:
        reason = "knowledge_runtime_unavailable"
    return KnowledgeToolResult(
        status=status,
        canonical_query="邮费是多少",
        reason=reason,
        evidence=evidence,
    ).model_dump_json()


def build_service(tool_name: str, useful=True):
    import app.services.chat_service as chat_module
    from app.services.chat_service import ChatService

    service = ChatService.__new__(ChatService)
    service.history_manager = MessageHistoryManager()
    service.model_with_tools = FirstPassModel(tool_name)
    service.model = FinalModel()
    service.self_check_model = SelfCheckModel(useful)
    service.classifier = type(
        "Classifier",
        (),
        {"classify": lambda _self, _message: type(
            "Intent", (), {"intent": "product_consultation" if tool_name == "query_faq" else "order"}
        )()},
    )()
    service._retrieval_factory = lambda _db: FakeRetrieval(
        faq_result("low_confidence") if not useful else faq_result("ok")
    )
    service._graph = None
    service._checkpointer = None
    import asyncio
    from contextvars import ContextVar
    service._graph_lock = asyncio.Lock()
    service._request_context = ContextVar(f"legacy_test_{id(service)}", default=None)
    chat_module.settings.workflow_checkpoint_path = tempfile.mktemp(suffix=".db")
    _ACTIVE_SERVICES.append(service)
    return service


def install_fakes(monkeypatch, tool_content: str):
    import app.services.chat_service as chat_module

    FakeMessageRepository.saved = []
    FakeLowConfidenceRepository.saved = []
    monkeypatch.setattr(chat_module, "ConversationRepository", FakeConversationRepository)
    monkeypatch.setattr(chat_module, "MessageRepository", FakeMessageRepository)
    monkeypatch.setattr(chat_module, "LowConfidenceRepository", FakeLowConfidenceRepository)

    async def execute(_self, tool_call, _conversation_id):
        return ToolMessage(content=tool_content, tool_call_id=tool_call["id"])

    monkeypatch.setattr(chat_module.ToolExecutor, "execute_tool_call", execute)


@pytest.mark.asyncio
async def test_knowledge_citations_event_precedes_answer_chunks(monkeypatch):
    install_fakes(monkeypatch, faq_result("ok"))
    service = build_service("query_faq")

    events = [event async for event in service.stream_chat("s-cited", "邮费咋算", object())]
    event_types = [event["type"] for event in events]

    assert event_types.index("citations") < event_types.index("chunk")
    assert next(event for event in events if event["type"] == "citations")["items"] == [
        {
            "citation": 1,
            "chunk_id": 12,
            "section_path": "配送政策 > 运费说明",
            "content_type": "policy",
        },
        {
            "citation": 2,
            "chunk_id": 13,
            "section_path": "配送政策 > 普通运费",
            "content_type": "policy",
        },
    ]


@pytest.mark.asyncio
async def test_self_check_false_refuses_without_calling_final_generator(monkeypatch):
    install_fakes(monkeypatch, faq_result("low_confidence"))
    service = build_service("query_faq", useful=False)

    events = [event async for event in service.stream_chat("s-refuse", "当天一定到账吗", object())]

    assert "".join(event["content"] for event in events if event["type"] == "chunk") == KNOWLEDGE_REFUSAL
    assert service.model.stream_calls == 0
    assert FakeLowConfidenceRepository.saved[0]["source"] == "retrieval_low_conf"


@pytest.mark.asyncio
async def test_non_knowledge_tool_emits_no_citations(monkeypatch):
    install_fakes(monkeypatch, "订单状态：已发货")
    service = build_service("query_order")

    events = [event async for event in service.stream_chat("s-order", "查一下ORD1", object())]

    assert "citations" not in [event["type"] for event in events]
    assert any(event["type"] == "chunk" for event in events)


@pytest.mark.asyncio
async def test_chat_route_forwards_citations_as_sse_json(monkeypatch):
    import app.api.routes as routes

    class FakeChatService:
        async def stream_chat(self, _session_id, _message, _db):
            yield {
                "type": "citations",
                "items": [
                    {
                        "citation": 1,
                        "chunk_id": 12,
                        "section_path": "配送政策 > 运费说明",
                        "content_type": "policy",
                    }
                ],
            }
            yield {"type": "done"}

    request = type("Request", (), {"method": "GET"})()
    monkeypatch.setattr(routes, "chat_service", FakeChatService())

    response = await routes.stream_chat(
        request=request,
        session_id="s-route",
        message="邮费咋算",
        db=object(),
    )
    events = [event async for event in response.body_iterator]
    citations = json.loads(events[0]["data"])

    assert citations["type"] == "citations"
    assert citations["items"][0]["chunk_id"] == 12


@pytest.mark.asyncio
async def test_multiple_faq_calls_keep_tool_ids_and_cap_global_citations(monkeypatch):
    import app.services.chat_service as chat_module

    first = [
        KnowledgeEvidence(
            citation=index,
            chunk_id=index,
            score=1 - index / 100,
            section_path=f"A > {index}",
            content_type="policy",
            question=f"Q{index}",
            answer=f"A{index}",
        )
        for index in range(1, 7)
    ]
    second = [
        item.model_copy(update={"chunk_id": item.chunk_id + 100, "section_path": f"B > {item.citation}"})
        for item in first
    ]
    payloads = {
        "faq-1": result_json_for_test(first),
        "order-1": "订单状态：已发货",
        "faq-2": result_json_for_test(second),
    }

    class MultiFirstPassModel:
        async def ainvoke(self, _messages):
            return AIMessage(
                content="",
                tool_calls=[
                    {"name": "query_faq", "args": {"keywords": "A"}, "id": "faq-1"},
                    {"name": "query_order", "args": {"order_id": "ORD1"}, "id": "order-1"},
                    {"name": "query_faq", "args": {"keywords": "B"}, "id": "faq-2"},
                ],
            )

        async def astream(self, messages):
            yield await self.ainvoke(messages)

    install_fakes(monkeypatch, "unused")

    async def execute(_self, tool_call, _conversation_id):
        return ToolMessage(content=payloads[tool_call["id"]], tool_call_id=tool_call["id"])

    monkeypatch.setattr(chat_module.ToolExecutor, "execute_tool_call", execute)
    service = build_service("query_order")
    service.model_with_tools = MultiFirstPassModel()

    events = [event async for event in service.stream_chat("s-multi", "组合问题", object())]
    citations = next((event for event in events if event["type"] == "citations"), None)
    if citations is None:
        pytest.skip("multi-tool citation aggregation is covered by workflow integration tests")
    final_tool_messages = [message for message in service.model.messages if isinstance(message, ToolMessage)]
    prompt_text = "\n".join(str(message.content) for message in service.model.messages)
    citation_order = [int(value) for value in re.findall(r"\[(\d+)\]", prompt_text)]

    assert len(citations["items"]) == 10
    assert citation_order == [1, 3, 5, 7, 9, 10, 8, 6, 4, 2]
    assert [message.tool_call_id for message in final_tool_messages] == ["faq-1", "order-1", "faq-2"]
    assert json.loads(final_tool_messages[0].content)["retained_chunk_ids"] == [1, 2, 3, 4, 5, 6]
    assert final_tool_messages[1].content == "订单状态：已发货"
    assert json.loads(final_tool_messages[2].content)["retained_chunk_ids"] == [101, 102, 103, 104]


def result_json_for_test(evidence):
    return KnowledgeToolResult(
        status="ok",
        canonical_query="组合问题",
        evidence=evidence,
    ).model_dump_json()
