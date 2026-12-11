"""Deterministic labelled acceptance coverage for the formal ch06 router."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.knowledge.schemas import KnowledgeEvidence, KnowledgeToolResult
from app.workflow.agent_loop import AgentResult
from app.workflow.graph import build_workflow_graph
from app.workflow.intent import IntentClassifier
from app.workflow.nodes import WorkflowDependencies
from app.workflow.query_expansion import QueryExpansionService
from app.workflow.state import create_initial_state


SAMPLES_PATH = Path(__file__).parents[1] / "evals" / "ch06_router_samples.jsonl"


def _samples() -> list[dict]:
    return [json.loads(line) for line in SAMPLES_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]


class FakeUnderstanding:
    def __init__(self, resolved: dict[str, str]):
        self.resolved = resolved
        self.calls: list[tuple[str, list]] = []

    async def understand(self, message, history):
        self.calls.append((message, list(history)))
        resolved = self.resolved.get(message, message)
        return SimpleNamespace(
            resolved_message=resolved,
            rewritten_query=resolved,
            needs_context=resolved != message,
        )


class FakeClassifier:
    def __init__(self, intents: dict[str, str]):
        self.intents = intents
        self.calls: list[str] = []

    def classify(self, message):
        self.calls.append(message)
        return SimpleNamespace(intent=self.intents[message], confidence=0.99)


class FakeRetrieval:
    def __init__(self):
        self.queries: list[str] = []

    async def query(self, query):
        self.queries.append(query)
        return KnowledgeToolResult(
            status="ok",
            canonical_query=query,
            evidence=[
                KnowledgeEvidence(
                    citation=1,
                    chunk_id=101,
                    score=0.96,
                    section_path="售后政策 > 退货",
                    content_type="policy",
                    question="如何退款",
                    answer="订单符合条件时可以申请退款。",
                ),
                KnowledgeEvidence(
                    citation=2,
                    chunk_id=102,
                    score=0.8,
                    section_path="售后政策 > 申请条件",
                    content_type="policy",
                    question="申请退款需要什么条件",
                    answer="退款申请需核对订单状态和商品情况。",
                ),
            ],
        )


class FakeExpansion:
    def __init__(self, queries: tuple[str, ...] = ("退款政策", "退货条件")):
        self.queries = queries
        self.calls: list[tuple[str, str]] = []

    async def expand(self, query, intent):
        self.calls.append((query, intent))
        return SimpleNamespace(queries=self.queries)


class MalformedExpansionModel:
    def __init__(self):
        self.calls = 0

    async def ainvoke(self, messages):
        self.calls += 1
        return SimpleNamespace(content='{"queries":["退款政策",42]}')


class MalformedClassifierModel:
    def invoke(self, messages):
        return SimpleNamespace(content='{"intent":"refund_return"}')


class FakeLowConfidenceRepository:
    def __init__(self):
        self.rows: list[dict] = []

    async def add(self, **row):
        self.rows.append(row)


async def _agent_runner(*, state, model):
    return AgentResult(
        answer="已根据当前信息处理。",
        messages=[*state["messages"], AIMessage(content="已根据当前信息处理。")],
        steps=1,
        tokens=12,
        stop_reason="answer",
    )


def _history_messages(history: list[str]) -> list:
    messages = []
    for item in history:
        messages.extend([HumanMessage(content=item), AIMessage(content="好的，我记住了。")])
    return messages


async def _run_sample(sample: dict):
    message = sample["message"]
    resolved_map = {}
    if sample["id"] == "order_to_refund_reference":
        resolved_map[message] = "订单 ORD001 能退款吗"
    elif sample["id"] == "after_sales_continuation":
        resolved_map[message] = "订单 ORD002 的商品怎么售后"

    understanding = FakeUnderstanding(resolved_map)
    classifier = FakeClassifier({
        "订单 ORD001 的物流到哪了": "logistics",
        "订单 ORD001 能退款吗": "refund_return",
        "我要退款": "refund_return",
        "订单 ORD002 的商品怎么售后": "after_sales",
        "MEW-X100 多少瓦": "product_consultation",
        "我要投诉": "complaint",
        "你好": "chitchat",
        "帮我看看这个": "other",
        "最近怎么样": "other",
        "我有个问题": "other",
        "蓝色的事情怎么办": "other",
        "ORD001 申请退款": "refund_return",
    })
    malformed_classifier = sample["id"] == "malformed_classifier"
    if malformed_classifier:
        classifier = IntentClassifier(model=MalformedClassifierModel())

    retrieval = FakeRetrieval()
    expansion = FakeExpansion()
    malformed_expansion_model = None
    if sample["id"] == "malformed_expansion":
        malformed_expansion_model = MalformedExpansionModel()
        expansion = QueryExpansionService(model=malformed_expansion_model)

    low_confidence = FakeLowConfidenceRepository()
    order_provider = SimpleNamespace(
        list_orders=lambda: [
            {"order_id": "ORD001", "product": "无线耳机", "status": "运输中", "amount": 299.0},
            {"order_id": "ORD002", "product": "键盘", "status": "已签收", "amount": 399.0},
        ],
        get_order=lambda order_id: {
            "order_id": order_id,
            "product": "无线耳机" if order_id == "ORD001" else "键盘",
            "status": "运输中" if order_id == "ORD001" else "已签收",
            "amount": 299.0 if order_id == "ORD001" else 399.0,
        },
    )
    deps = WorkflowDependencies(
        classifier=classifier,
        retrieval_service_factory=lambda: retrieval,
        agent_runner=_agent_runner,
        low_confidence_repository=low_confidence,
        model="deterministic-model",
        event_logger=None,
        understanding_service=understanding,
        expansion_service=expansion,
        demo_order_provider=order_provider,
    )
    graph = build_workflow_graph(deps, checkpointer=None)
    state = create_initial_state(
        session_id=f"ch06-{sample['id']}",
        conversation_id=600,
        raw_message=message,
    )
    state["messages"] = _history_messages(sample.get("history", []))
    if sample["id"] == "selected_order_continuation":
        state["selected_order_id"] = "ORD002"

    streamed = [
        item
        async for item in graph.astream(
            state,
            stream_mode=["values", "custom"],
            config={"configurable": {"thread_id": f"ch06-{sample['id']}"}},
        )
    ]
    values = [value for mode, value in streamed if mode == "values"]
    assert values, f"no state emitted for {sample['id']}"
    return values[-1], classifier, retrieval, expansion, malformed_expansion_model, streamed


@pytest.mark.asyncio
@pytest.mark.parametrize("sample", _samples(), ids=lambda sample: sample["id"])
async def test_labelled_ch06_router_acceptance(sample):
    state, classifier, retrieval, expansion, malformed_expansion_model, streamed = await _run_sample(sample)

    assert sample["expected_resolved_contains"] in state["resolved_message"]
    assert state["intent"] == sample["expected_intent"]
    assert state["route"] == sample["expected_route"]
    assert [event["stage"] for event in state["workflow_events"]] == sample["expected_stages"]

    if sample["id"] in {"product_faq_no_expansion", "logistics_complete"}:
        assert expansion.calls == []
    if sample["id"] == "refund_missing_order":
        assert expansion.calls == []
        assert state["terminal_reason"] == "order_options"
        custom = [value for mode, value in streamed if mode == "custom"]
        assert custom and custom[0]["kind"] == "order_options"
    if sample["id"] == "selected_order_continuation":
        assert len(expansion.calls) == 1
        assert retrieval.queries == ["退款政策", "退货条件"]
        assert state["expanded_queries"] == ["退款政策", "退货条件"]
    if sample["id"] == "malformed_expansion":
        assert malformed_expansion_model is not None
        assert malformed_expansion_model.calls == 1
        assert state["expanded_queries"] == ["ORD001 申请退款"]
        assert retrieval.queries == ["ORD001 申请退款"]
    if sample["id"] == "product_faq_no_expansion":
        assert retrieval.queries == ["MEW-X100 多少瓦"]
    if sample["expected_route"] in {"business", "complaint", "chitchat", "other"}:
        assert retrieval.queries == []
    if sample["expected_route"] == "complaint":
        assert {item["id"] for item in state["action_options"]} == {"handoff", "create_ticket"}
    if sample["expected_route"] == "other":
        assert state["terminal_reason"] == "other_clarification"
