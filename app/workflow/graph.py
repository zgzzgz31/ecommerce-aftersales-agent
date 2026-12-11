"""StateGraph construction for the deterministic customer workflow."""

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.workflow.nodes import (
    WorkflowDependencies,
    agent_node,
    ticket_confirmation_node,
    chitchat_response,
    classify_intent,
    complaint_response,
    confidence_gate,
    knowledge_retrieval,
    log_event,
    refusal_response,
    resolve_reference,
    route_intent,
    rewrite_query,
    refund_order_slot,
    refund_order_options,
    refund_order_lookup,
    refund_query_expansion,
    refund_policy_retrieval,
    other_response,
)
from app.workflow.state import WorkflowState
from app.observability.langfuse import graph_runtime_config
from langgraph.config import get_config


def _route_after_intent(state: WorkflowState) -> str:
    return state["route"]


def _route_after_confidence(state: WorkflowState) -> str:
    return (
        "refusal"
        if state["terminal_reason"] in {"knowledge_refused", "knowledge_unavailable"}
        else "agent"
    )


def runtime_config(graph_config: dict, intent: str, settings):
    """Add trace callbacks and safe metadata to one graph invocation."""
    return graph_runtime_config(graph_config, intent, settings)


def update_trace_intent(callback, intent: str, state: WorkflowState) -> None:
    """Attach the classified intent without copying message content to metadata."""
    setter = getattr(callback, 'set_classified_intent', None)
    if callable(setter):
        setter(intent, str(state.get('session_id') or state.get('conversation_id')))
        return
    # Langfuse v3 keeps this operation on the client held by the LangChain
    # callback; older integrations exposed it directly on the callback.
    updater = getattr(callback, "update_current_trace", None)
    if not callable(updater):
        updater = getattr(getattr(callback, "client", None), "update_current_trace", None)
    if not callable(updater):
        return
    updater(
        session_id=str(state.get("session_id") or state.get("conversation_id")),
        metadata={"intent": intent},
        tags=[f"intent:{intent}"],
    )


def build_workflow_graph(
    dependencies: WorkflowDependencies, checkpointer
) -> CompiledStateGraph:
    """Build and compile the graph; callers supply configurable.thread_id at invoke."""

    async def classify_node(state):
        result = await classify_intent(state, dependencies)
        try:
            callbacks = get_config().get("callbacks")
            handlers = getattr(callbacks, "handlers", callbacks or [])
            intent = result.get("intent", "other")
            for callback in handlers:
                if callback.__class__.__module__.startswith("langfuse") or callable(getattr(callback, 'set_classified_intent', None)):
                    update_trace_intent(callback, intent, state)
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning("langfuse_trace_update_failed error_type=%s", type(exc).__name__)
        return result

    async def route_node(state):
        return await route_intent(state, dependencies)

    async def rewrite_node(state):
        return await rewrite_query(state, dependencies)

    async def retrieval_node(state):
        return await knowledge_retrieval(state, dependencies)

    async def confidence_node(state):
        return await confidence_gate(state, dependencies)

    async def agent_workflow_node(state):
        return await agent_node(state, dependencies)

    async def log_workflow_event(state):
        return await log_event(state, dependencies)

    async def refund_slot_node(state):
        return await refund_order_slot(state, dependencies)

    async def refund_options_node(state):
        return await refund_order_options(state, dependencies)

    async def refund_lookup_node(state):
        return await refund_order_lookup(state, dependencies)

    async def refund_expand_node(state):
        return await refund_query_expansion(state, dependencies)

    async def refund_retrieval_node(state):
        return await refund_policy_retrieval(state, dependencies)

    builder = StateGraph(WorkflowState)
    builder.add_node("resolve_reference", resolve_reference)
    builder.add_node("rewrite_query", rewrite_node)
    builder.add_node("classify_intent", classify_node)
    builder.add_node("route_intent", route_node)
    builder.add_node("knowledge_retrieval", retrieval_node)
    builder.add_node("confidence_gate", confidence_node)
    builder.add_node("refusal_response", refusal_response)
    builder.add_node("complaint_response", complaint_response)
    builder.add_node("chitchat_response", chitchat_response)
    builder.add_node("other_response", other_response)
    builder.add_node("refund_order_slot", refund_slot_node)
    builder.add_node("refund_order_options", refund_options_node)
    builder.add_node("refund_order_lookup", refund_lookup_node)
    builder.add_node("refund_query_expansion", refund_expand_node)
    builder.add_node("refund_policy_retrieval", refund_retrieval_node)
    builder.add_node("agent_node", agent_workflow_node)
    async def ticket_confirmation_workflow_node(state):
        return await ticket_confirmation_node(state, dependencies)
    builder.add_node("ticket_confirmation", ticket_confirmation_workflow_node)
    builder.add_node("log_event", log_workflow_event)

    builder.add_edge(START, "resolve_reference")
    builder.add_edge("resolve_reference", "rewrite_query")
    builder.add_edge("rewrite_query", "classify_intent")
    builder.add_edge("classify_intent", "route_intent")
    builder.add_conditional_edges(
        "route_intent",
        _route_after_intent,
        {
            "knowledge": "knowledge_retrieval",
            "business": "agent_node",
            "complaint": "complaint_response",
            "chitchat": "chitchat_response",
            "refund": "refund_order_slot",
            "other": "other_response",
        },
    )
    builder.add_conditional_edges(
        "refund_order_slot",
        lambda state: "options" if state.get("pending_slot") else "lookup",
        {"options": "refund_order_options", "lookup": "refund_order_lookup"},
    )
    builder.add_edge("refund_order_lookup", "refund_query_expansion")
    builder.add_edge("refund_query_expansion", "refund_policy_retrieval")
    builder.add_edge("refund_policy_retrieval", "confidence_gate")
    builder.add_edge("knowledge_retrieval", "confidence_gate")
    builder.add_conditional_edges(
        "confidence_gate",
        _route_after_confidence,
        {"agent": "agent_node", "refusal": "refusal_response"},
    )
    builder.add_conditional_edges(
        "agent_node",
        lambda state: "ticket_confirmation" if state.get("terminal_reason") == "ticket_pending" else "log_event",
        {"ticket_confirmation": "ticket_confirmation", "log_event": "log_event"},
    )
    builder.add_conditional_edges(
        "ticket_confirmation",
        lambda state: "log_event",
        {"log_event": "log_event"},
    )
    for terminal in (
        "refusal_response",
        "complaint_response",
        "chitchat_response",
        "other_response",
        "refund_order_options",
    ):
        builder.add_edge(terminal, "log_event")
    builder.add_edge("log_event", END)
    return builder.compile(checkpointer=checkpointer)
