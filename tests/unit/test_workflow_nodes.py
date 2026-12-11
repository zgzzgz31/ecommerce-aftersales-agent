import os

os.environ.setdefault("OPENAI_API_BASE", "https://example.test/v1")
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("MODEL_NAME", "test-model")
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///test.db")

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.knowledge.schemas import KnowledgeEvidence, KnowledgeToolResult
from app.workflow.nodes import (
    WorkflowDependencies,
    classify_intent,
    confidence_gate,
    knowledge_retrieval,
    refund_order_slot,
    refund_query_expansion,
    refund_policy_retrieval,
    refund_order_lookup,
    refund_order_options,
    rewrite_query,
    agent_node,
)
from app.workflow.agent_loop import AgentResult
from app.workflow.state import create_initial_state


class FakeRetrieval:
    def __init__(self, result):
        self.result = result
        self.queries = []

    async def query(self, message):
        self.queries.append(message)
        return self.result


class FakeRepository:
    def __init__(self):
        self.rows = []

    async def add(self, **row):
        self.rows.append(row)


def dependencies(retrieval, repository):
    return WorkflowDependencies(
        classifier=None,
        retrieval_service_factory=lambda: retrieval,
        agent_runner=None,
        low_confidence_repository=repository,
        model=None,
        event_logger=None,
    )


@pytest.mark.asyncio
async def test_clear_return_progress_with_focused_order_skips_rewrite_model():
    from types import SimpleNamespace
    class Offline:
        async def understand(self,*args):raise ConnectionError('offline')
    state=create_initial_state(session_id='progress',conversation_id=1,raw_message='这笔订单的退货申请进度到哪了？')
    state['selected_order_id']='ORD002'
    update=await rewrite_query(state,SimpleNamespace(understanding_service=Offline()))
    assert 'ORD002' in update['resolved_message']
    assert '进度' in update['rewritten_query']


@pytest.mark.asyncio
async def test_generic_return_faq_does_not_rewrite_itself_into_old_order():
    from types import SimpleNamespace
    class ShouldNotRun:
        async def understand(self,*args):raise AssertionError('General question has no reference to resolve')
    state=create_initial_state(session_id='faq',conversation_id=1,raw_message='如何申请退货')
    state['selected_order_id']='ORD002'
    update=await rewrite_query(state,SimpleNamespace(understanding_service=ShouldNotRun()))
    assert update['rewritten_query']=='如何申请退货'
    assert not update['understanding_needs_context']


class FakeUnderstanding:
    async def understand(self, message, history):
        return type("Understanding", (), {
            "resolved_message": "resolved " + message,
            "rewritten_query": "rewritten " + message,
            "needs_context": True,
        })()


class FakeExpansion:
    def __init__(self, queries):
        self.queries = queries
        self.calls = []

    async def expand(self, query, intent):
        self.calls.append((query, intent))
        return type("Expansion", (), {"queries": tuple(self.queries)})()


class FakeProvider:
    def __init__(self):
        self.calls = 0


@pytest.mark.asyncio
async def test_agent_node_drops_orphan_historical_tool_messages_before_model_call():
    captured = {}

    async def runner(*, state, model):
        captured["messages"] = list(state["messages"])
        captured["model_context_messages"] = list(state["model_context_messages"])
        return AgentResult(
            answer="可以",
            messages=list(state["messages"]),
            steps=1,
            tokens=1,
            stop_reason="answer",
        )

    state = create_initial_state(
        session_id="orphan-tool",
        conversation_id=1,
        raw_message="这个订单能退吗",
    )
    state["model_context_messages"] = [
        SystemMessage(content="system"),
        HumanMessage(content="之前查过订单"),
        ToolMessage(content="订单结果", tool_call_id="synthetic-old-tool"),
        HumanMessage(content="这个订单能退吗"),
    ]
    deps = WorkflowDependencies(
        classifier=None,
        retrieval_service_factory=lambda: None,
        agent_runner=runner,
        low_confidence_repository=None,
        model=object(),
        event_logger=None,
    )

    await agent_node(state, deps)

    assert not any(isinstance(message, ToolMessage) for message in captured["messages"])
    assert not any(
        isinstance(message, ToolMessage)
        for message in captured["model_context_messages"]
    )

    def list_orders(self):
        self.calls += 1
        return [{"order_id": "ORD001", "product": "耳机", "status": "运输中", "amount": 299.0}]


@pytest.mark.asyncio
async def test_rewrite_query_uses_history_and_persists_understanding_fields():
    state = create_initial_state(session_id="s1", conversation_id=31, raw_message="它能退吗")
    state["messages"] = []
    deps = dependencies(FakeRetrieval(None), FakeRepository())
    deps = WorkflowDependencies(**{**deps.__dict__, "understanding_service": FakeUnderstanding()})
    update = await rewrite_query(state, deps)
    assert update["resolved_message"] == "resolved 它能退吗"
    assert update["rewritten_query"] == "rewritten 它能退吗"
    assert update["understanding_needs_context"] is True


@pytest.mark.asyncio
async def test_agent_node_uses_projection_and_returns_only_new_messages(monkeypatch):
    captured = {}

    async def run_agent(*, state, model):
        captured["messages"] = list(state["messages"])
        return AgentResult(
            answer="new answer",
            messages=[*state["messages"], AIMessage(content="new answer")],
            steps=1,
            tokens=3,
            stop_reason="answer",
        )

    monkeypatch.setattr("app.workflow.nodes.get_stream_writer", lambda: lambda _event: None)
    state = create_initial_state(session_id="s1", conversation_id=31, raw_message="current")
    state["messages"] = [HumanMessage(content="checkpoint current", id="db-message-1")]
    state["model_context_messages"] = [
        SystemMessage(content="rules"),
        HumanMessage(content="prior context"),
        HumanMessage(content="current"),
    ]
    deps = WorkflowDependencies(
        classifier=None,
        retrieval_service_factory=lambda: FakeRetrieval(None),
        agent_runner=run_agent,
        low_confidence_repository=FakeRepository(),
        model="fake-model",
        event_logger=None,
    )

    update = await agent_node(state, deps)

    assert [message.content for message in captured["messages"]] == [
        "rules",
        "prior context",
        "current",
    ]
    assert [message.content for message in update["messages"]] == ["new answer"]


@pytest.mark.asyncio
async def test_refund_slot_without_order_id_sets_pending_and_does_not_call_provider():
    state = create_initial_state(session_id="s1", conversation_id=31, raw_message="我要退款")
    state["rewritten_query"] = "我要退款"
    provider = FakeProvider()
    deps = WorkflowDependencies(**{**dependencies(FakeRetrieval(None), FakeRepository()).__dict__, "demo_order_provider": provider})
    update = await refund_order_slot(state, deps)
    assert update["pending_slot"] == "order_id"
    assert update["pending_business_message"] == "我要退款"
    assert provider.calls == 0


@pytest.mark.asyncio
async def test_refund_slot_does_not_extract_order_id_from_rewritten_query():
    state = create_initial_state(session_id="s1", conversation_id=31, raw_message="我要退款")
    state["resolved_message"] = "我要退款"
    state["rewritten_query"] = "ORD001 退款"

    update = await refund_order_slot(state, dependencies(FakeRetrieval(None), FakeRepository()))

    assert update["pending_slot"] == "order_id"
    assert update["selected_order_id"] is None


@pytest.mark.asyncio
async def test_refund_slot_reuses_order_id_from_previous_user_message():
    state = create_initial_state(session_id="s1", conversation_id=31, raw_message="这个能退吗")
    state["resolved_message"] = "订单 ORD001 的商品能退吗"
    state["rewritten_query"] = "订单 ORD001 商品退货条件"
    state["messages"] = [
        HumanMessage(content="订单 ORD001 的物流到哪了"),
        AIMessage(content="订单正在运输中"),
        HumanMessage(content="这个能退吗"),
    ]

    update = await refund_order_slot(
        state, dependencies(FakeRetrieval(None), FakeRepository())
    )

    assert update["selected_order_id"] == "ORD001"
    assert update["pending_slot"] is None


@pytest.mark.asyncio
async def test_refund_expansion_and_policy_retrieval_deduplicate_queries_and_chunks():
    state = create_initial_state(session_id="s1", conversation_id=31, raw_message="ORD001 退款")
    state.update({"rewritten_query": "ORD001 退款", "intent": "refund_return", "expanded_queries": ["q1", "q1", "q2"]})
    result_a = result().model_copy(update={"canonical_query": "q1", "evidence": [
        KnowledgeEvidence(citation=1, chunk_id=17, score=0.4, section_path="A", content_type="policy", question="q", answer="low"),
        KnowledgeEvidence(citation=2, chunk_id=18, score=0.7, section_path="B", content_type="policy", question="q", answer="b"),
    ]})
    result_b = result().model_copy(update={"canonical_query": "q2", "evidence": [
        KnowledgeEvidence(citation=1, chunk_id=17, score=0.9, section_path="A", content_type="policy", question="q", answer="high"),
    ]})
    class Retrieval:
        def __init__(self): self.queries = []
        async def query(self, query):
            self.queries.append(query)
            return result_a if query == "q1" else result_b
    retrieval = Retrieval()
    deps = dependencies(retrieval, FakeRepository())
    expanded = await refund_query_expansion(state, WorkflowDependencies(**{**deps.__dict__, "expansion_service": FakeExpansion(["q1", "q1", "q2"])}))
    state.update(expanded)
    policy = await refund_policy_retrieval(state, deps)
    assert retrieval.queries == ["q1", "q2"]
    evidence = policy["knowledge_result"]["evidence"]
    assert [item["chunk_id"] for item in evidence] == [17, 18]
    assert evidence[0]["score"] == 0.9
    assert [item["citation"] for item in evidence] == [1, 2]


@pytest.mark.asyncio
async def test_refund_policy_retrieval_does_not_promote_low_confidence_evidence():
    state = create_initial_state(session_id="s1", conversation_id=31, raw_message="退款政策")
    state.update({"rewritten_query": "退款政策", "expanded_queries": ["q1"]})
    retrieval = FakeRetrieval(result(status="low_confidence", score=0.99, reason="below_status_threshold"))

    policy = await refund_policy_retrieval(state, dependencies(retrieval, FakeRepository()))

    assert policy["knowledge_result"]["status"] == "low_confidence"
    assert policy["knowledge_result"]["evidence"][0]["score"] == 0.99


@pytest.mark.asyncio
async def test_refund_order_options_emits_serializable_items(monkeypatch):
    state = create_initial_state(session_id="s1", conversation_id=31, raw_message="退款")
    events = []
    monkeypatch.setattr("app.workflow.nodes.get_stream_writer", lambda: events.append)
    provider = FakeProvider()
    base = dependencies(FakeRetrieval(None), FakeRepository())
    deps = WorkflowDependencies(**{**base.__dict__, "demo_order_provider": provider})
    update = await refund_order_options(state, deps)
    assert len(events) == 1
    assert events[0]["kind"] == "order_options"
    assert [item["order_id"] for item in events[0]["items"]] == ["ORD001", "ORD002", "ORD003"]
    assert [item["amount"] for item in events[0]["items"]] == [299.0, 599.0, 899.0]
    assert all(set(item) == {"order_id", "product", "status", "amount"} for item in events[0]["items"])
    assert update["terminal_reason"] == "order_options"


@pytest.mark.asyncio
async def test_empty_orders_clear_pending_selection_and_offer_help_instead_of_invisible_cards(monkeypatch):
    from types import SimpleNamespace
    state=create_initial_state(session_id='empty',conversation_id=1,raw_message='我想申请退货')
    state['pending_slot']='order_id'
    events=[]
    monkeypatch.setattr('app.workflow.nodes.get_stream_writer',lambda:events.append)
    update=await refund_order_options(state,SimpleNamespace(demo_order_provider=SimpleNamespace(list_orders=lambda:[])))
    assert '请选择' not in update['response_text']
    assert '订单' in update['response_text'] and '人工' in update['response_text']
    assert update['pending_slot'] is None and update['pending_business_message'] is None
    assert not any(e['kind']=='order_options' for e in events)
    assert [item['id'] for item in update['action_options']]==['handoff']


@pytest.mark.asyncio
async def test_selected_order_resolves_missing_number_before_query_expansion():
    from types import SimpleNamespace
    calls=[]
    class Expansion:
        async def expand(self,query,intent):
            calls.append(query)
            return SimpleNamespace(queries=[query])
    state=create_initial_state(session_id='selected',conversation_id=1,raw_message='我没有订单号，我想申请退货')
    state.update({'selected_order_id':'ORD002','rewritten_query':'没有订单号如何申请退货','intent':'refund_return'})
    update=await refund_query_expansion(state,SimpleNamespace(expansion_service=Expansion()))
    assert '没有订单号' not in calls[0]
    assert '退货' in calls[0]
    assert update['expanded_queries']==calls


def result(status="ok", score=0.8, reason=None):
    evidence = []
    if score is not None:
        evidence = [
            KnowledgeEvidence(
                citation=1,
                chunk_id=17,
                score=score,
                section_path="Returns",
                content_type="policy",
                question="Can I return it?",
                answer="Yes.",
            )
        ]
    return KnowledgeToolResult(
        status=status,
        canonical_query="return policy",
        reason=reason,
        evidence=evidence,
    )


@pytest.mark.asyncio
async def test_knowledge_retrieval_queries_once_and_stores_json_compatible_result():
    retrieval = FakeRetrieval(result())
    deps = dependencies(retrieval, FakeRepository())
    state = create_initial_state(
        session_id="s1", conversation_id=31, raw_message="Can I return it?"
    )
    state["resolved_message"] = "Can I return this item?"
    state["rewritten_query"] = "Can I return this item?"

    update = await knowledge_retrieval(state, deps)

    assert retrieval.queries == ["Can I return this item?"]
    assert update["knowledge_result"] == result().model_dump(mode="json")
    assert isinstance(update["knowledge_result"]["evidence"], list)


@pytest.mark.asyncio
async def test_confidence_gate_accepts_ok_evidence_at_existing_threshold(monkeypatch):
    from app.workflow import nodes

    monkeypatch.setattr(nodes, "_knowledge_min_score", lambda: 0.5)
    monkeypatch.setattr(nodes, "_knowledge_min_evidence_count", lambda: 1)
    monkeypatch.setattr(nodes, "_knowledge_min_score_margin", lambda: 0.0)
    repo = FakeRepository()
    state = create_initial_state(
        session_id="s1", conversation_id=31, raw_message="Can I return it?"
    )
    state["knowledge_result"] = result(score=0.5).model_dump(mode="json")

    update = await confidence_gate(state, dependencies(FakeRetrieval(None), repo))

    assert update["terminal_reason"] == "knowledge_confident"
    assert update["confidence_reason"] is None
    assert repo.rows == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("knowledge_result", "expected_reason"),
    [
        (result(status="low_confidence", score=None, reason="no_candidates"), "no_candidates"),
        (result(status="ok", score=None), "no_knowledge_evidence"),
        (result(status="ok", score=0.49), "rerank_score_below_threshold"),
    ],
)
async def test_confidence_gate_refuses_and_persists_once(
    monkeypatch, knowledge_result, expected_reason
):
    from app.workflow import nodes

    monkeypatch.setattr(nodes, "_knowledge_min_score", lambda: 0.5)
    monkeypatch.setattr(nodes, "_knowledge_min_evidence_count", lambda: 1)
    monkeypatch.setattr(nodes, "_knowledge_min_score_margin", lambda: 0.0)
    repo = FakeRepository()
    state = create_initial_state(
        session_id="s1", conversation_id=31, raw_message="Can I return it?"
    )
    state["knowledge_result"] = knowledge_result.model_dump(mode="json")

    update = await confidence_gate(state, dependencies(FakeRetrieval(None), repo))

    assert update["terminal_reason"] == "knowledge_refused"
    assert update["confidence_reason"] == expected_reason
    assert len(repo.rows) == 1
    assert {
        key: value for key, value in repo.rows[0].items() if key != "retrieved_chunks"
    } == {
        "conversation_id": 31,
        "raw_question": "Can I return it?",
        "source": "retrieval_low_conf",
        "reason": expected_reason,
    }
    if knowledge_result.evidence:
        assert repo.rows[0]["retrieved_chunks"][0]["chunk_id"] == 17
    else:
        assert "retrieved_chunks" not in repo.rows[0]


@pytest.mark.asyncio
async def test_unavailable_knowledge_is_not_persisted_as_low_confidence():
    repo = FakeRepository()
    state = create_initial_state(
        session_id="s1", conversation_id=31, raw_message="Can I return it?"
    )
    state["knowledge_result"] = result(
        status="unavailable", score=None, reason="runtime_down"
    ).model_dump(mode="json")

    update = await confidence_gate(state, dependencies(FakeRetrieval(None), repo))

    assert update["terminal_reason"] == "knowledge_unavailable"
    assert update["confidence_reason"] == "runtime_down"
    assert repo.rows == []
