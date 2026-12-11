import os

os.environ.setdefault("OPENAI_API_BASE", "https://example.test/v1")
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("MODEL_NAME", "test-model")
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///test.db")

from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from app.knowledge.schemas import KnowledgeEvidence, KnowledgeToolResult
from app.workflow.agent_loop import AgentResult
from app.workflow.graph import build_workflow_graph
from app.workflow.nodes import WorkflowDependencies
from app.workflow.state import create_initial_state


@pytest.fixture(autouse=True)
def isolated_confidence_gate(monkeypatch):
    from app.config import settings
    # These routing tests use one synthetic evidence item, not the live
    # calibrated retrieval set. Threshold calibration has separate tests.
    monkeypatch.setattr(settings, "knowledge_confidence_min_evidence_count", 1)


class FakeClassifier:
    def __init__(self, intent):
        self.intent = intent
        self.messages = []

    def classify(self, message):
        self.messages.append(message)
        return SimpleNamespace(intent=self.intent, reason="deterministic test")


class FakeRetrieval:
    def __init__(self, retrieval_result):
        self.result = retrieval_result
        self.queries = []

    async def query(self, message):
        self.queries.append(message)
        return self.result


class FakeRepository:
    def __init__(self):
        self.rows = []

    async def add(self, **row):
        self.rows.append(row)


def good_result(score=0.8):
    return KnowledgeToolResult(
        status="ok",
        canonical_query="policy",
        evidence=[
            KnowledgeEvidence(
                citation=1,
                chunk_id=9,
                score=score,
                section_path="Returns",
                content_type="policy",
                question="Can I return it?",
                answer="Yes.",
            )
        ],
    )


def make_dependencies(intent, retrieval_result=None):
    classifier = FakeClassifier(intent)
    retrieval = FakeRetrieval(retrieval_result or good_result())
    repository = FakeRepository()
    runner_calls = []
    logged = []

    async def agent_runner(*, state, model):
        runner_calls.append((state, model))
        return AgentResult(
            answer="Agent answer",
            messages=[*state["messages"], AIMessage(content="Agent answer")],
            steps=1,
            tokens=8,
            stop_reason="answer",
        )

    async def event_logger(event):
        logged.append(event)

    deps = WorkflowDependencies(
        classifier=classifier,
        retrieval_service_factory=lambda: retrieval,
        agent_runner=agent_runner,
        low_confidence_repository=repository,
        model="fake-model",
        event_logger=event_logger,
        understanding_service=type("Understanding", (), {"understand": lambda self, message, history: SimpleNamespace(resolved_message=message, rewritten_query=message, needs_context=False)})(),
        expansion_service=type("Expansion", (), {"expand": lambda self, query, intent: SimpleNamespace(queries=(query,))})(),
        demo_order_provider=type("Orders", (), {"get_order": lambda self, order_id: {"order_id": order_id, "product": "耳机", "status": "运输中", "amount": 299.0}, "list_orders": lambda self: [{"order_id": "ORD001", "product": "耳机", "status": "运输中", "amount": 299.0}]})(),
    )
    return deps, classifier, retrieval, repository, runner_calls, logged


@pytest.mark.asyncio
async def test_formal_router_rewrite_precedes_classification_and_other_never_retrieves():
    deps, classifier, retrieval, _, runner_calls, _ = make_dependencies("other")
    calls = []
    class Understanding:
        async def understand(self, message, history):
            calls.append(("rewrite", message, list(history)))
            return SimpleNamespace(resolved_message="resolved", rewritten_query="clarified query", needs_context=False)
    deps = WorkflowDependencies(**{**deps.__dict__, "understanding_service": Understanding()})
    graph = build_workflow_graph(deps, checkpointer=None)
    state = await graph.ainvoke(initial_state("ambiguous"), config={"configurable": {"thread_id": "formal-other"}})
    assert classifier.messages == ["clarified query"]
    assert calls[0][0] == "rewrite"
    assert state["intent_confidence"] == 0.0
    assert retrieval.queries == []
    assert runner_calls == []
    assert state["terminal_reason"] == "other_clarification"
    assert [event["stage"] for event in state["workflow_events"]][:4] == ["resolve_reference", "rewrite_query", "classify_intent", "route_intent"]


@pytest.mark.asyncio
@pytest.mark.parametrize("intent", ["refund_return", "after_sales"])
async def test_formal_refund_without_order_id_emits_options_and_ends(intent, monkeypatch):
    deps, _, retrieval, _, runner_calls, _ = make_dependencies(intent)
    graph = build_workflow_graph(deps, checkpointer=None)
    streamed = [item async for item in graph.astream(
        initial_state("请帮我退款"), stream_mode=["values", "custom"],
        config={"configurable": {"thread_id": f"refund-options-{intent}"}}
    )]
    state = next(value for mode, value in reversed(streamed) if mode == "values")
    custom_events = [value for mode, value in streamed if mode == "custom"]
    assert state["route"] == "refund"
    assert state["terminal_reason"] == "order_options"
    assert len(custom_events) == 1
    assert custom_events[0]["kind"] == "order_options"
    assert set(custom_events[0]["items"][0]) == {"order_id", "product", "status", "amount"}
    assert retrieval.queries == []
    assert runner_calls == []


@pytest.mark.asyncio
async def test_invalid_refund_order_id_never_reaches_retrieval():
    deps, _, retrieval, _, runner_calls, _ = make_dependencies("refund_return")
    graph = build_workflow_graph(deps, checkpointer=None)
    state = await graph.ainvoke(initial_state("订单 ORD999 要退款"), config={"configurable": {"thread_id": "invalid-order"}})
    assert state["terminal_reason"] == "order_options"
    assert retrieval.queries == []
    assert runner_calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("message", ["退换货政策", "退款规则是什么", "退货需要什么条件"])
async def test_refund_policy_question_retrieves_knowledge_without_order_selector(message):
    deps, _, retrieval, _, runner_calls, _ = make_dependencies("refund_return")
    graph = build_workflow_graph(deps, checkpointer=None)

    state = await graph.ainvoke(
        initial_state(message), config={"configurable": {"thread_id": f"policy-{message}"}}
    )

    assert state["route"] == "knowledge"
    assert retrieval.queries == [message]
    assert [event["stage"] for event in state["workflow_events"]][4:] == [
        "knowledge_retrieval", "confidence_gate", "agent_node", "log_event"
    ]
    assert len(runner_calls) == 1


def initial_state(message="Can I return it?"):
    return create_initial_state(
        session_id="session-1", conversation_id=42, raw_message=message
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("intent", "route"),
    [
        ("product_consultation", "knowledge"),
        ("refund_return", "refund"),
        ("logistics", "business"),
        ("order", "business"),
        ("after_sales", "refund"),
        ("complaint", "complaint"),
        ("chitchat", "chitchat"),
    ],
)
async def test_graph_routes_each_intent_with_expected_calls_and_stage_order(intent, route):
    deps, classifier, retrieval, repository, runner_calls, logged = make_dependencies(intent)
    graph = build_workflow_graph(deps, checkpointer=None)

    state = await graph.ainvoke(initial_state(), config={"configurable": {"thread_id": "session-1"}})

    assert state["intent"] == intent
    assert state["route"] == route
    assert classifier.messages == ["Can I return it?"]
    assert len(retrieval.queries) == (1 if route == "knowledge" else 0)
    assert len(runner_calls) == (1 if route in {"knowledge", "business"} else 0)
    assert repository.rows == []
    stages = [event["stage"] for event in state["workflow_events"]]
    assert stages[:4] == ["resolve_reference", "rewrite_query", "classify_intent", "route_intent"]
    assert stages[-1] == "log_event"
    if route == "knowledge":
        assert stages[4:] == ["knowledge_retrieval", "confidence_gate", "agent_node", "log_event"]
    elif route == "refund":
        assert stages[4:] == ["refund_order_slot", "refund_order_options", "log_event"]
    elif route == "business":
        assert stages[4:] == ["agent_node", "log_event"]
    else:
        response_stage = "complaint_response" if route == "complaint" else "chitchat_response"
        assert stages[4:] == [response_stage, "log_event"]
    assert [event["stage"] for event in logged] == stages
    assert state["resolved_message"] == state["raw_message"]

    if route == "complaint":
        assert state["response_text"]
        assert {option["id"] for option in state["action_options"]} == {"handoff", "create_ticket"}
        assert {option["label"] for option in state["action_options"]} == {"转人工", "建工单"}
        assert state["terminal_reason"] == "complaint_response"
    if route == "chitchat":
        assert state["response_text"]
        assert state["action_options"] == []
        assert state["terminal_reason"] == "chitchat_response"


@pytest.mark.asyncio
async def test_low_confidence_knowledge_refuses_before_agent_and_saves_one_row(monkeypatch):
    from app.workflow import nodes

    monkeypatch.setattr(nodes, "_knowledge_min_score", lambda: 0.5)
    low_result = good_result(score=0.49)
    deps, _, retrieval, repository, runner_calls, _ = make_dependencies(
        "product_consultation", low_result
    )
    graph = build_workflow_graph(deps, checkpointer=None)

    state = await graph.ainvoke(initial_state(), config={"configurable": {"thread_id": "session-1"}})

    assert len(retrieval.queries) == 1
    assert runner_calls == []
    assert state["terminal_reason"] == "knowledge_refused"
    assert state["confidence_reason"] == "rerank_score_below_threshold"
    assert state["response_text"]
    assert len(repository.rows) == 1
    stages = [event["stage"] for event in state["workflow_events"]]
    assert stages == [
        "resolve_reference",
        "rewrite_query",
        "classify_intent",
        "route_intent",
        "knowledge_retrieval",
        "confidence_gate",
        "refusal_response",
        "log_event",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("score", [float("nan"), float("inf"), float("-inf")])
async def test_nonfinite_knowledge_score_refuses_and_persists_before_agent(
    monkeypatch, score
):
    from app.workflow import nodes

    monkeypatch.setattr(nodes, "_knowledge_min_score", lambda: 0.5)
    deps, _, retrieval, repository, runner_calls, _ = make_dependencies(
        "product_consultation", good_result(score=score)
    )
    graph = build_workflow_graph(deps, checkpointer=None)

    state = await graph.ainvoke(
        initial_state(), config={"configurable": {"thread_id": "session-nonfinite"}}
    )

    assert len(retrieval.queries) == 1
    assert runner_calls == []
    assert state["terminal_reason"] == "knowledge_refused"
    assert state["confidence_reason"] == "invalid_evidence_score"
    assert len(repository.rows) == 1
    assert repository.rows[0]["reason"] == "invalid_evidence_score"


@pytest.mark.asyncio
async def test_graph_checkpointer_restores_state_for_same_thread_and_closes_connection(tmp_path):
    from app.workflow.checkpointer import create_checkpointer

    path = tmp_path / "workflow.db"
    saver = await create_checkpointer(str(path))
    try:
        deps, classifier, _, _, _, logged = make_dependencies("chitchat")
        graph = build_workflow_graph(deps, checkpointer=saver)
        config = {"configurable": {"thread_id": "session-persist"}}
        first = await graph.ainvoke(initial_state("first message"), config=config)
        first_turn_logged = list(logged)
        second = await graph.ainvoke(
            {"raw_message": "second message", "session_id": "session-persist", "conversation_id": 42},
            config=config,
        )

        assert classifier.messages == ["first message", "second message"]
        assert second["raw_message"] == "second message"
        assert any(event["stage"] == "chitchat_response" for event in first["workflow_events"])
        assert sum(event["stage"] == "chitchat_response" for event in second["workflow_events"]) == 2
        second_turn_logged = logged[len(first_turn_logged) :]
        assert [event["stage"] for event in second_turn_logged] == [
            "resolve_reference",
            "rewrite_query",
            "classify_intent",
            "route_intent",
            "chitchat_response",
            "log_event",
        ]
        assert [event["stage"] for event in first_turn_logged] == [
            "resolve_reference",
            "rewrite_query",
            "classify_intent",
            "route_intent",
            "chitchat_response",
            "log_event",
        ]
    finally:
        await saver.aclose()

    assert saver.conn._running is False or saver.conn._connection is None


@pytest.mark.asyncio
async def test_checkpointer_async_context_closes_owned_connection(tmp_path):
    from app.workflow.checkpointer import create_checkpointer

    path = tmp_path / "context-workflow.db"
    async with await create_checkpointer(str(path)) as saver:
        assert path.exists()
        assert saver.is_setup is True

    assert saver._closed is True
