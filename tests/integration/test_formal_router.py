from types import SimpleNamespace

import pytest

from app.knowledge.schemas import KnowledgeEvidence, KnowledgeToolResult
from app.workflow.agent_loop import AgentResult
from app.workflow.graph import build_workflow_graph
from app.workflow.nodes import WorkflowDependencies
from app.workflow.state import create_initial_state


class Classifier:
    def __init__(self, intent):
        self.intent = intent
        self.messages = []

    def classify(self, message):
        self.messages.append(message)
        return SimpleNamespace(intent=self.intent, confidence=0.91)


class Retrieval:
    def __init__(self):
        self.queries = []

    async def query(self, query):
        self.queries.append(query)
        return KnowledgeToolResult(
            status="ok",
            canonical_query=query,
            evidence=[
                KnowledgeEvidence(citation=1, chunk_id=1, score=0.9, section_path="Returns", content_type="policy", question="q", answer="a"),
                KnowledgeEvidence(citation=2, chunk_id=2, score=0.8, section_path="Returns > Conditions", content_type="policy", question="conditions", answer="Check order status before applying."),
            ],
        )


@pytest.mark.asyncio
async def test_formal_router_valid_refund_reaches_agent_after_policy_gate():
    classifier = Classifier("refund_return")
    retrieval = Retrieval()
    runner_calls = []

    async def agent_runner(*, state, model):
        runner_calls.append(state)
        return AgentResult(answer="done", messages=state["messages"], steps=1, tokens=1, stop_reason="answer")

    deps = WorkflowDependencies(
        classifier=classifier,
        retrieval_service_factory=lambda: retrieval,
        agent_runner=agent_runner,
        low_confidence_repository=SimpleNamespace(add=lambda **kwargs: None),
        model="fake",
        event_logger=None,
        understanding_service=SimpleNamespace(understand=lambda message, history: SimpleNamespace(resolved_message=message, rewritten_query=message, needs_context=False)),
        expansion_service=SimpleNamespace(expand=lambda query, intent: SimpleNamespace(queries=(query,))),
        demo_order_provider=SimpleNamespace(get_order=lambda order_id: {"order_id": order_id, "product": "耳机", "status": "运输中", "amount": 299.0}, list_orders=lambda: []),
    )
    graph = build_workflow_graph(deps, checkpointer=None)
    final = await graph.ainvoke(create_initial_state(session_id="s", conversation_id=1, raw_message="ORD001 退款"), config={"configurable": {"thread_id": "formal-valid"}})
    assert classifier.messages == ["ORD001 退款"]
    assert final["intent_confidence"] == 0.91
    assert final["order_context"] == {"order_id": "ORD001", "product": "耳机", "status": "运输中", "amount": 299.0}
    assert retrieval.queries == ["ORD001 退款"]
    assert len(runner_calls) == 1
    assert [event["stage"] for event in final["workflow_events"]] == [
        "resolve_reference", "rewrite_query", "classify_intent", "route_intent", "refund_order_slot",
        "refund_order_lookup", "refund_query_expansion", "refund_policy_retrieval", "confidence_gate", "agent_node", "log_event"
    ]
