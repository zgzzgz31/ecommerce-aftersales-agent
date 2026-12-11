"""Typed state contracts shared by the LangGraph workflow."""

from dataclasses import dataclass
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from app.knowledge.schemas import KnowledgeToolResult

Intent = Literal[
    "logistics",
    "order",
    "product_consultation",
    "refund_return",
    "after_sales",
    "complaint",
    "chitchat",
    "other",
]
Route = Literal["knowledge", "business", "complaint", "chitchat", "refund", "other"]
ActionKind = Literal["frontend_simulation", "tool_confirmation"]


class ActionOption(TypedDict):
    """A user-selectable action returned with a workflow response."""

    id: Literal["handoff", "create_ticket"]
    label: str
    kind: ActionKind


class WorkflowStageEvent(TypedDict, total=False):
    """Serializable, redacted stage event emitted by workflow nodes."""

    stage: str
    intent: Intent | None
    route: Route | None
    step: int
    status: str


@dataclass(frozen=True)
class AgentLimits:
    """Per-turn resource limits for the bounded agent loop."""

    max_steps: int = 4
    max_tokens: int = 6000


class WorkflowState(TypedDict):
    session_id: str
    conversation_id: int
    raw_message: str
    resolved_message: str
    rewritten_query: str
    understanding_needs_context: bool
    intent: Intent | None
    intent_confidence: float | None
    route: Route | None
    pending_slot: str | None
    selected_order_id: str | None
    expanded_queries: list[str]
    order_context: dict[str, object] | None
    pending_business_message: str | None
    pending_ticket: dict[str, Any] | None
    ticket_draft: dict[str, str] | None
    ticket_decision: Literal["confirm", "cancel"] | None
    pending_tool_call_id: str | None
    # Complete checkpoint history.  The graph reducer merges new messages by
    # message id, so replaying a persisted row does not duplicate it.
    messages: Annotated[list[BaseMessage], add_messages]
    # Rendered views used by understanding and the ReAct model respectively.
    # These are projections and must never be fed back into ``messages``.
    history_context_messages: list[BaseMessage]
    model_context_messages: list[BaseMessage]
    summary_upto_msg_id: int | None
    layer1_from_msg_id: int | None
    knowledge_result: KnowledgeToolResult | None
    confidence_reason: str | None
    confidence_features: dict[str, Any] | None
    evidence_snapshot: list[dict[str, Any]]
    agent_steps: int
    agent_tokens: int
    max_agent_steps: int
    max_agent_tokens: int
    action_options: list[ActionOption]
    response_text: str | None
    workflow_events: list[WorkflowStageEvent]
    terminal_reason: str | None


def create_initial_state(
    *,
    session_id: str,
    conversation_id: int,
    raw_message: str,
    agent_limits: AgentLimits | None = None,
) -> WorkflowState:
    """Construct a fresh state with no model or tool output yet."""

    return WorkflowState(
        session_id=session_id,
        conversation_id=conversation_id,
        raw_message=raw_message,
        resolved_message=raw_message,
        rewritten_query=raw_message,
        understanding_needs_context=False,
        intent=None,
        intent_confidence=None,
        route=None,
        pending_slot=None,
        selected_order_id=None,
        expanded_queries=[],
        order_context=None,
        pending_business_message=None,
        pending_ticket=None,
        ticket_draft=None,
        ticket_decision=None,
        pending_tool_call_id=None,
        messages=[],
        history_context_messages=[],
        model_context_messages=[],
        summary_upto_msg_id=None,
        layer1_from_msg_id=None,
        knowledge_result=None,
        confidence_reason=None,
        confidence_features=None,
        evidence_snapshot=[],
        agent_steps=0,
        agent_tokens=0,
        max_agent_steps=(agent_limits or AgentLimits()).max_steps,
        max_agent_tokens=(agent_limits or AgentLimits()).max_tokens,
        action_options=[],
        response_text=None,
        workflow_events=[],
        terminal_reason=None,
    )
