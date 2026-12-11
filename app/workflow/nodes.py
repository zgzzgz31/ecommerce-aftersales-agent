"""Deterministic nodes and injected dependencies for the workflow graph."""

from __future__ import annotations

import inspect
import logging
import re
from dataclasses import dataclass
from copy import deepcopy
from math import isfinite
from typing import Any, Callable
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.config import get_stream_writer
from langgraph.types import interrupt

from app.config import settings
from app.knowledge.generation_control import KNOWLEDGE_REFUSAL, KNOWLEDGE_UNAVAILABLE
from app.knowledge.schemas import EvidenceConfidenceFeatures, KnowledgeToolResult
from app.workflow.intent import route_intent as select_route
from app.workflow.demo_orders import get_demo_order, list_demo_orders
from app.workflow.state import WorkflowState
from app.workflow.business_inputs import explicit_ticket_request, order_ids, ticket_request_match, explicit_return_progress, general_return_inquiry, return_inquiry_text
from app.workflow.refund_context import says_no_order, refund_user_conditions

logger = logging.getLogger(__name__)

COMPLAINT_RESPONSE = "非常抱歉给您带来了不好的体验，我们会认真处理您的反馈。"
CHITCHAT_RESPONSE = "您好！我是小阳智能客服，很高兴为您服务。"


@dataclass(frozen=True)
class WorkflowDependencies:
    classifier: Any
    retrieval_service_factory: Callable[[], Any]
    agent_runner: Callable[..., Any]
    low_confidence_repository: Any
    model: Any
    event_logger: Callable[..., Any] | None
    understanding_service: Any = None
    expansion_service: Any = None
    demo_order_provider: Any = None
    ticket_confirmation_runner: Callable[..., Any] | None = None


async def _resolve(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _stage(state: WorkflowState, stage: str, **details: Any) -> list[dict[str, Any]]:
    event = {"stage": stage}
    for name in ("intent", "route"):
        value = details.get(name, state.get(name))
        if value is not None:
            event[name] = value
    for name in ("step", "status"):
        if name in details:
            event[name] = details[name]
    return [*state.get("workflow_events", []), event]


def _knowledge_min_score() -> float:
    return settings.knowledge_confidence_top1_min_score


def _knowledge_min_evidence_count() -> int:
    return settings.knowledge_confidence_min_evidence_count


def _knowledge_min_score_margin() -> float:
    return settings.knowledge_confidence_min_score_margin


async def resolve_reference(state: WorkflowState) -> dict[str, Any]:
    return {
        "resolved_message": state["raw_message"],
        "workflow_events": _stage(state, "resolve_reference"),
    }


async def rewrite_query(state: WorkflowState, dependencies: WorkflowDependencies) -> dict[str, Any]:
    current=return_inquiry_text(state['raw_message'],state.get('history_context_messages') or state.get('messages') or [])
    if general_return_inquiry(current):
        return {'resolved_message':current,'rewritten_query':current,'understanding_needs_context':False,
                'workflow_events':_stage(state,'rewrite_query')}
    focused=(order_ids(state['raw_message']) or [state.get('selected_order_id')])[-1]
    if explicit_return_progress(state['raw_message']) and focused:
        query=f'订单{focused}的退货申请进度'
        return {'resolved_message':query,'rewritten_query':query,'understanding_needs_context':True,
                'workflow_events':_stage(state,'rewrite_query')}
    service = dependencies.understanding_service
    if service is None:
        resolved = rewritten = state.get("resolved_message", state["raw_message"])
        needs_context = False
    else:
        # An empty history projection is meaningful: it means this is the
        # first turn.  Falling back to checkpoint messages here would feed the
        # current user message to the understanding model twice.
        history = (
            state.get("history_context_messages", [])
            if "history_context_messages" in state
            else state.get("messages", [])
        )
        result = await _resolve(service.understand(
            state.get("resolved_message", state["raw_message"]), list(history)
        ))
        resolved = getattr(result, "resolved_message", state["resolved_message"])
        rewritten = getattr(result, "rewritten_query", resolved)
        needs_context = bool(getattr(result, "needs_context", False))
    return {
        "resolved_message": resolved,
        "rewritten_query": rewritten,
        "understanding_needs_context": needs_context,
        "workflow_events": _stage(state, "rewrite_query"),
    }


async def classify_intent(
    state: WorkflowState, dependencies: WorkflowDependencies
) -> dict[str, Any]:
    raw_message = state["raw_message"]
    result = await _resolve(
        dependencies.classifier.classify(
            state.get("rewritten_query") or state.get("resolved_message") or raw_message
        )
    )
    intent = result.intent if hasattr(result, "intent") else result["intent"]
    confidence = getattr(result, "confidence", result.get("confidence") if isinstance(result, dict) else 0.0)
    return {
        "intent": intent,
        "intent_confidence": confidence,
        "workflow_events": _stage(state, "classify_intent", intent=intent),
    }


async def route_intent(
    state: WorkflowState, dependencies: WorkflowDependencies
) -> dict[str, Any]:
    del dependencies
    # Policy-vs-action routing is based on the user's explicit wording. A model
    # rewrite must not turn an action request such as "我要退款" into a policy query.
    current=return_inquiry_text(state['raw_message'],state.get('history_context_messages') or state.get('messages') or [])
    general_return=general_return_inquiry(current)
    route = ('knowledge' if general_return else
             'business' if _ticket_flow_active(state) else select_route(state['intent'],state['raw_message']))
    return {
        "route": route,
        'pending_slot':None if route=='knowledge' else state.get('pending_slot'),
        'pending_business_message':None if route=='knowledge' else state.get('pending_business_message'),
        "ticket_draft": state.get("ticket_draft") if _ticket_flow_active(state) and not general_return else None,
        "workflow_events": _stage(state, "route_intent", route=route),
    }


async def knowledge_retrieval(
    state: WorkflowState, dependencies: WorkflowDependencies
) -> dict[str, Any]:
    service = await _resolve(dependencies.retrieval_service_factory())
    result = await _resolve(service.query(state.get("rewritten_query") or state["resolved_message"]))
    parsed = KnowledgeToolResult.model_validate(result)
    return {
        "knowledge_result": parsed.model_dump(mode="json"),
        "workflow_events": _stage(state, "knowledge_retrieval", status=parsed.status),
    }


_TICKET_TYPE_ALIASES = {
    "refund": ("refund", "\u9000\u6b3e", "\u9000\u8d27", "\u9000\u6362"),
    "complaint": ("complaint", "\u6295\u8bc9", "\u4e0d\u6ee1\u610f"),
    "technical": ("technical", "\u6280\u672f", "\u6545\u969c", "\u7ef4\u4fee", "\u552e\u540e"),
    "other": ("other", "\u5176\u4ed6", "\u54a8\u8be2"),
}
_TICKET_SLOT_QUESTION_MARKERS = (
    "?", "？", "有没有", "是否", "怎么", "怎么办", "多少", "哪", "吗",
    "查询", "请问", "能否", "能不能", "可以吗", "查一下", "查订单", "查物流",
    "查下", "政策", "规则", "能退", "能换", "新问题",
)


def _has_explicit_ticket_request(state: WorkflowState) -> bool:
    # Authorization is per-turn. A prior request in conversation history must
    # not authorize a new ticket side effect on an unrelated later question.
    return explicit_ticket_request(str(state.get("raw_message") or ""))


def _ticket_missing_fields_response(missing: list[str]) -> str:
    labels = {
        "description": "\u95ee\u9898\u63cf\u8ff0",
        "ticket_type": "\u5de5\u5355\u7c7b\u578b",
    }
    fields = "、".join(labels[field] for field in missing)
    return f"\u5982\u679c\u60a8\u8981\u5efa\u5de5\u5355\uff0c\u8bf7\u5148\u8865\u5145{fields}\u3002"


def _ticket_flow_active(state: WorkflowState) -> bool:
    """Return whether this turn belongs to an in-progress ticket draft."""

    if _has_explicit_ticket_request(state):
        return True
    current = " ".join(str(state.get("raw_message") or "").split()).strip()
    if not state.get("ticket_draft") or not current or any(marker in current for marker in ("取消", "不用了", "不建", "先不", "换个话题", "联系人工", "转人工")):
        return False
    if re.search(r"(?:工单)?类型\s*[:：]|(?:问题)?描述\s*[:：]", current):
        return True
    return len(current) <= 300 and not any(marker in current for marker in _TICKET_SLOT_QUESTION_MARKERS)


def _ticket_field_candidates(state: WorkflowState) -> tuple[str | None, str | None]:
    """Extract only explicitly supplied ticket slots; never invent values."""
    draft = {} if _has_explicit_ticket_request(state) else dict(state.get("ticket_draft") or {})
    text = " ".join(str(state.get("raw_message") or "").split())
    ticket_type = draft.get("ticket_type")
    description = draft.get("description")
    explicit_type = re.search(r"(?:(?:工单)?类型|ticket_type)\s*(?:是|为|：|:)\s*([^，,。；;]+)", text)
    if explicit_type:
        ticket_type = None
    request = ticket_request_match(text)
    # Only the request/type clause can label a ticket. A description that says
    # "物流退回了" must not silently override the user's selected type.
    type_text = explicit_type.group(1) if explicit_type else (request.group(0) if request else text)
    for canonical, aliases in _TICKET_TYPE_ALIASES.items():
        if any(alias in type_text.lower() for alias in aliases):
            ticket_type = canonical
            break
    if not ticket_type and "物流" in type_text:
        ticket_type = "other"
    match = re.search(r"(?:问题描述|问题|描述|原因|description)\s*(?:是|为|：|:)\s*(.+)", text)
    if match:
        description = match.group(1).strip(" ，,。；;.") or description
    else:
        candidate = text[request.end():] if request else text
        if request and not candidate.strip(" ：:，,。；;."):
            prefix = text[:request.start()].strip(" ：:，,。；;.")
            prefix = re.sub(r"(?:请|麻烦|帮我|给我|我要|我想|想|请您|能不能|可以|再|一?个)+$", "", prefix).strip(" ：:，,。；;.")
            candidate = prefix
        candidate = re.sub(r"(?:(?:工单)?类型|ticket_type)\s*(?:是|为|：|:)\s*[^，,。；;]+", "", candidate).strip(" ：:，,。；;.")
        is_type_only = any(candidate.lower() in aliases for aliases in _TICKET_TYPE_ALIASES.values()) or candidate in {"物流", "物流工单"}
        if candidate and not is_type_only and (request or draft):
            description = candidate
    return ticket_type, description


def _ticket_preview_from_text(state: WorkflowState) -> dict[str, Any] | None:
    if state.get("ticket_decision") == "confirm":
        return None
    if not _ticket_flow_active(state):
        return None
    ticket_type, description = _ticket_field_candidates(state)
    missing = [
        field
        for field, value in (("description", description), ("ticket_type", ticket_type))
        if not value
    ]
    if missing:
        return {"missing": missing, "response": _ticket_missing_fields_response(missing),
                "draft": {key: value for key, value in (("ticket_type", ticket_type), ("description", description)) if value} or {"active": "true"}}
    tool_call_id = f"ticket-request-{state.get('conversation_id')}-{uuid4().hex}"
    return {
        "preview": {
            "kind": "ticket_preview",
            "conversation_id": state.get("conversation_id"),
            "tool_call_id": tool_call_id,
            "ticket_type": ticket_type,
            "description": description,
            "args": {"ticket_type": ticket_type, "description": description},
        }
    }


def _emit_ticket_fields(missing: list[str]) -> None:
    get_stream_writer()({
        "kind": "ticket_fields",
        "missing": list(missing),
        "options": [
            {"value": "refund", "label": "退款 / 退货"},
            {"value": "complaint", "label": "投诉"},
            {"value": "technical", "label": "售后 / 技术支持"},
            {"value": "other", "label": "其他"},
        ],
    })


def _ensure_ticket_tool_context(
    model_messages: list[Any],
    tool_call: dict[str, Any],
    result_message: ToolMessage,
) -> list[Any]:
    """Keep provider-valid assistant-tool-result ordering on confirmation."""

    messages = list(model_messages)
    call_id = str(tool_call.get("id", ""))
    has_matching_call = any(
        isinstance(message, AIMessage)
        and any(str(item.get("id", "")) == call_id for item in (message.tool_calls or []))
        for message in messages
    )
    if not has_matching_call:
        messages.append(
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": call_id,
                        "name": str(tool_call.get("name", "create_ticket")),
                        "args": dict(tool_call.get("args") or {}),
                    }
                ],
            )
        )
    messages.append(result_message)
    return messages


async def refund_order_slot(state: WorkflowState, dependencies: WorkflowDependencies) -> dict[str, Any]:
    del dependencies
    if says_no_order(state['raw_message']) and not order_ids(state['raw_message']):
        return {'pending_slot':'order_id', 'selected_order_id':None,
                'pending_business_message':state['raw_message'],
                'workflow_events':_stage(state,'refund_order_slot',status='missing')}
    prior_history = state.get("history_context_messages", [])
    checkpoint_messages = state.get("messages", [])
    user_history = [
        str(message.content)
        for message in [*prior_history, *checkpoint_messages]
        if isinstance(message, HumanMessage)
    ]
    # Current explicit id wins; then the latest explicit id from this session.
    # Do not mine assistant prose (it may contain example order numbers).
    current_ids = order_ids(state["raw_message"])
    history_ids = [item for message in user_history for item in order_ids(message)]
    selected = state.get("selected_order_id")
    # Selection state is carried only while it is the latest focused order.
    focused = current_ids[-1] if current_ids else selected or (history_ids[-1] if history_ids else None)
    order_id = focused if focused and get_demo_order(focused) is not None else None
    if order_id:
        return {"selected_order_id": order_id, "pending_slot": None,
                "workflow_events": _stage(state, "refund_order_slot", status="resolved")}
    return {"pending_slot": "order_id", "selected_order_id": None, "pending_business_message": state["raw_message"],
            "workflow_events": _stage(state, "refund_order_slot", status="missing")}


async def refund_order_options(state: WorkflowState, dependencies: WorkflowDependencies) -> dict[str, Any]:
    provider = dependencies.demo_order_provider
    orders = provider.list_orders() if provider is not None and hasattr(provider, "list_orders") else list_demo_orders()
    if says_no_order(state['raw_message']) and not order_ids(state['raw_message']):
        orders = []
    if not orders:
        response = '暂未找到可选择的订单。请核对购买账号或提供订单号，也可以联系人工协助核实；目前未提交任何退货申请。'
        return {'messages':[AIMessage(content=response)], 'response_text':response,
                'pending_slot':None, 'pending_business_message':None, 'selected_order_id':None,
                'action_options':[{'id':'handoff','label':'联系人工','kind':'frontend_simulation'}],
                'terminal_reason':'no_orders',
                'workflow_events':_stage(state,'refund_order_options',status='empty')}
    keys = ("order_id", "product", "status", "amount")
    items = [{key: order[key] for key in keys if key in order} for order in orders]
    get_stream_writer()({"kind": "order_options", "items": items})
    response = "请选择要处理的订单"
    return {"messages": [AIMessage(content=response)], "response_text": response, "action_options": [],
            "terminal_reason": "order_options", "workflow_events": _stage(state, "refund_order_options", status="complete")}


async def refund_order_lookup(state: WorkflowState, dependencies: WorkflowDependencies) -> dict[str, Any]:
    order_id = state.get("selected_order_id")
    provider = dependencies.demo_order_provider
    order = (provider.get_order(order_id) if provider is not None and hasattr(provider, "get_order") else get_demo_order(order_id))
    return {"order_context": deepcopy(order) if order is not None else None,
            "workflow_events": _stage(state, "refund_order_lookup", status="found" if order else "missing")}


async def refund_query_expansion(state: WorkflowState, dependencies: WorkflowDependencies) -> dict[str, Any]:
    query = state.get("rewritten_query") or state["resolved_message"]
    if state.get('selected_order_id') and re.search(r'(?:没|无|找不到|不记得|忘记).{0,6}订单(?:号|编号)', query):
        # Selecting a card has resolved the missing identifier. Do not keep
        # evaluating the obsolete "without order number" question.
        query = f"订单{state['selected_order_id']}的退货条件与申请流程"
    try:
        result = await _resolve(dependencies.expansion_service.expand(query, state["intent"])) if dependencies.expansion_service else [query]
        queries = getattr(result, "queries", result)
        queries = list(dict.fromkeys(q.strip() for q in queries if isinstance(q, str) and q.strip()))[:3]
    except Exception:
        queries = []
    return {"expanded_queries": queries or [query], "workflow_events": _stage(state, "refund_query_expansion", status="complete")}


async def refund_policy_retrieval(state: WorkflowState, dependencies: WorkflowDependencies) -> dict[str, Any]:
    merged = {}
    first_result = None
    first_non_ok = None
    for query in dict.fromkeys(state.get("expanded_queries") or [state.get("rewritten_query") or state["resolved_message"]]):
        try:
            service = await _resolve(dependencies.retrieval_service_factory())
            result = KnowledgeToolResult.model_validate(await _resolve(service.query(query)))
        except Exception:
            continue
        first_result = first_result or result
        if result.status != "ok":
            first_non_ok = first_non_ok or result
            continue
        for evidence in result.evidence:
            previous = merged.get(evidence.chunk_id)
            if previous is None or evidence.score > previous.score:
                merged[evidence.chunk_id] = evidence
    if merged:
        evidence = sorted(merged.values(), key=lambda item: item.score, reverse=True)
        normalized = [item.model_copy(update={"citation": index}) for index, item in enumerate(evidence, 1)]
        parsed = KnowledgeToolResult(status="ok", canonical_query=state.get("rewritten_query") or state["resolved_message"], evidence=normalized)
    elif first_non_ok is not None:
        parsed = first_non_ok
    elif first_result is not None:
        parsed = first_result
    else:
        parsed = KnowledgeToolResult(status="unavailable", canonical_query=state.get("rewritten_query") or state["resolved_message"], reason="retrieval_unavailable")
    return {"knowledge_result": parsed.model_dump(mode="json"), "workflow_events": _stage(state, "refund_policy_retrieval", status=parsed.status)}


async def other_response(state: WorkflowState) -> dict[str, Any]:
    response = "抱歉，我还不太确定您的需求。请补充说明您想咨询的内容。"
    return {"messages": [AIMessage(content=response)], "response_text": response, "action_options": [],
            "terminal_reason": "other_clarification", "workflow_events": _stage(state, "other_response", status="complete")}


async def confidence_gate(
    state: WorkflowState, dependencies: WorkflowDependencies
) -> dict[str, Any]:
    raw_result = state.get("knowledge_result")
    try:
        result = KnowledgeToolResult.model_validate(raw_result)
    except (TypeError, ValueError):
        result = None

    reason = None
    source = "retrieval_low_conf"
    if result is None:
        reason = "invalid_knowledge_result"
    elif result.status != "ok":
        reason = result.reason or f"retrieval_{result.status}"
        if result.status == "unavailable":
            source = None
            reason = reason.removeprefix("self_check:")
        elif reason.startswith("self_check:"):
            # KnowledgeGenerationController already persisted this refusal.
            source = None
            reason = reason.removeprefix("self_check:")
    elif not result.evidence:
        reason = "no_knowledge_evidence"
    else:
        scores = [item.score for item in result.evidence]
        if any(not isfinite(score) for score in scores):
            reason = "invalid_evidence_score"
        elif scores[0] < _knowledge_min_score():
            reason = "rerank_score_below_threshold"
        elif sum(score >= _knowledge_min_score() for score in scores) < _knowledge_min_evidence_count():
            reason = "insufficient_effective_evidence"
        elif (
            (scores[0] - scores[1] if len(scores) > 1 else scores[0])
            < _knowledge_min_score_margin()
        ):
            reason = "rerank_score_margin_below_threshold"

    evidence = result.evidence if result is not None else []
    top1 = evidence[0].score if evidence else None
    top2 = evidence[1].score if len(evidence) > 1 else None
    threshold = _knowledge_min_score()
    confidence_features = EvidenceConfidenceFeatures(
        rerank_top1=top1,
        effective_evidence_count=sum(item.score >= threshold for item in evidence),
        top1_top2_margin=(top1 - top2 if top1 is not None and top2 is not None else top1),
        confident=reason is None,
        reason=reason,
    ).model_dump(mode="json")
    evidence_snapshot = [item.model_dump(mode="json") for item in evidence]

    if reason is not None:
        if source is not None:
            repository = dependencies.low_confidence_repository
            try:
                persist_kwargs = {
                    "conversation_id": state["conversation_id"],
                    "raw_question": state["raw_message"],
                    "source": source,
                    "reason": reason,
                }
                if evidence_snapshot:
                    persist_kwargs["retrieved_chunks"] = evidence_snapshot
                await _resolve(
                    repository.add(**persist_kwargs)
                )
            except Exception:
                logger.error("low_confidence_persist_failed source=%s", source)
        terminal_reason = (
            "knowledge_unavailable"
            if result is not None and result.status == "unavailable"
            else "knowledge_refused"
        )
        return {
            "confidence_reason": reason,
            "confidence_features": confidence_features,
            "evidence_snapshot": evidence_snapshot,
            "terminal_reason": terminal_reason,
            "workflow_events": _stage(
                state, "confidence_gate", status="refused"
            ),
        }

    return {
        "confidence_reason": None,
        "confidence_features": confidence_features,
        "evidence_snapshot": evidence_snapshot,
        "terminal_reason": "knowledge_confident",
        "workflow_events": _stage(state, "confidence_gate", status="accepted"),
    }


async def refusal_response(state: WorkflowState) -> dict[str, Any]:
    response = (
            KNOWLEDGE_UNAVAILABLE
            if state.get("terminal_reason") == "knowledge_unavailable"
            else KNOWLEDGE_REFUSAL
        )
    return {
        "messages": [AIMessage(content=response)],
        "response_text": response,
        "workflow_events": _stage(state, "refusal_response", status="refused"),
    }


async def complaint_response(state: WorkflowState) -> dict[str, Any]:
    response = COMPLAINT_RESPONSE
    return {
        "messages": [AIMessage(content=response)],
        "response_text": response,
        "action_options": [
            {"id": "handoff", "label": "转人工", "kind": "frontend_simulation"},
            {"id": "create_ticket", "label": "建工单", "kind": "tool_confirmation"},
        ],
        "terminal_reason": "complaint_response",
        "workflow_events": _stage(state, "complaint_response", status="complete"),
    }


async def chitchat_response(state: WorkflowState) -> dict[str, Any]:
    response = CHITCHAT_RESPONSE
    return {
        "messages": [AIMessage(content=response)],
        "response_text": response,
        "action_options": [],
        "terminal_reason": "chitchat_response",
        "workflow_events": _stage(state, "chitchat_response", status="complete"),
    }


async def agent_node(
    state: WorkflowState, dependencies: WorkflowDependencies
) -> dict[str, Any]:
    # Validate the explicit user draft before invoking/streaming the model.
    # Model-generated arguments must never supply missing user information.
    ticket_input = _ticket_preview_from_text(state)
    if ticket_input is not None:
        if ticket_input.get("missing"):
            _emit_ticket_fields(ticket_input["missing"])
            response = ticket_input["response"]
            return {
                "messages": [AIMessage(content=response)],
                "ticket_draft": ticket_input["draft"],
                "pending_ticket": None, "pending_tool_call_id": None,
                "response_text": response, "terminal_reason": "ticket_missing_fields",
                "workflow_events": _stage(state, "agent_node", status="ticket_missing_fields"),
            }
        preview = ticket_input["preview"]
        return {
            "messages": [], "ticket_draft": None,
            "pending_ticket": preview, "pending_tool_call_id": preview["tool_call_id"],
            "ticket_decision": None, "response_text": None, "terminal_reason": "ticket_pending",
            "workflow_events": _stage(state, "agent_node", status="ticket_pending"),
        }
    # The model consumes the bounded projection.  ``messages`` remains the
    # complete checkpoint history and must only receive newly generated items.
    projected_messages = list(
        state.get("model_context_messages") or state.get("messages", [])
    )
    preserve_resumed_tool = state.get("ticket_decision") == "confirm"
    messages = (
        projected_messages
        if preserve_resumed_tool
        else [
            message
            for message in projected_messages
            if not isinstance(message, ToolMessage)
            and getattr(message, "type", None) != "tool"
            and getattr(message, "role", None) != "tool"
        ]
    )
    removed_tool_messages = len(projected_messages) - len(messages)
    if removed_tool_messages:
        logger.info(
            "agent_context_removed_orphan_tools count=%s conversation_id=%s",
            removed_tool_messages,
            state.get("conversation_id"),
        )
    if not messages or not isinstance(messages[-1], HumanMessage):
        messages.append(HumanMessage(content=state["resolved_message"]))
    raw_result = state.get("knowledge_result")
    if raw_result is not None:
        try:
            result = KnowledgeToolResult.model_validate(raw_result)
        except (TypeError, ValueError):
            result = None
        if result is not None and result.evidence:
            get_stream_writer()(
                {
                    "kind": "citations",
                    "items": [
                        {
                            "citation": item.citation,
                            "chunk_id": item.chunk_id,
                            "section_path": item.section_path,
                            "content_type": item.content_type,
                        }
                        for item in result.evidence
                    ],
                }
            )
    result = await _resolve(
        dependencies.agent_runner(
            state={
                **state,
                "messages": messages,
                "model_context_messages": messages,
            },
            model=dependencies.model,
        )
    )
    result_messages = list(getattr(result, "messages", messages))
    # run_bare_agent returns the projection prefix followed by newly generated
    # AI/tool messages.  Return only the suffix so add_messages never stores a
    # second copy of historical projected messages.
    generated_messages = result_messages[len(messages):] if len(result_messages) >= len(messages) else result_messages
    pending_call = getattr(result, "pending_tool_call", None)
    if pending_call:
        if state.get('route') == 'refund':
            response = '目前我不能直接提交退货申请。请在这笔订单的详情页进入售后/退货入口办理；如果找不到入口，可以联系人工协助。当前没有创建工单，也没有提交退货。'
            return {'messages':[AIMessage(content=response)], 'pending_ticket':None,
                    'pending_tool_call_id':None, 'ticket_draft':None, 'response_text':response,
                    'action_options':[{'id':'handoff','label':'联系人工','kind':'frontend_simulation'}],
                    'terminal_reason':'refund_guidance',
                    'workflow_events':_stage(state,'agent_node',status='refund_guidance')}
        response = "\u5982\u9700\u5efa\u5de5\u5355\uff0c\u8bf7\u660e\u786e\u63d0\u51fa\u5e76\u8865\u5145\u5de5\u5355\u7c7b\u578b\u548c\u95ee\u9898\u63cf\u8ff0\uff0c\u786e\u8ba4\u9884\u89c8\u540e\u624d\u4f1a\u63d0\u4ea4\u3002"
        return {
            "messages": [AIMessage(content=response)],
            "pending_ticket": None, "pending_tool_call_id": None,
            "ticket_draft": None, "response_text": response,
            "terminal_reason": "ticket_request_not_explicit",
            "workflow_events": _stage(state, "agent_node", status="ticket_request_not_explicit"),
        }
    if state.get('route') == 'refund' and state.get('selected_order_id'):
        order = state.get('order_context') or {}
        if (order.get('status') == '已签收' and state.get('terminal_reason') == 'knowledge_confident'
            and getattr(result,'stop_reason','answer') == 'answer'
            and not any(word in state.get('raw_message','') for word in ('进度','审核结果','退款状态','退货状态'))):
            get_stream_writer()({'kind':'return_form','order_id':state['selected_order_id'],
                'product':order.get('product'),'amount':order.get('amount'),
                'conditions':refund_user_conditions(state)})
    return {
        "messages": generated_messages,
        "agent_steps": int(getattr(result, "steps", 0)),
        "agent_tokens": int(getattr(result, "tokens", 0)),
        "response_text": str(getattr(result, "answer", result)),
        "terminal_reason": getattr(result, "stop_reason", "answer"),
        "workflow_events": _stage(state, "agent_node", status="complete"),
    }


async def ticket_confirmation_node(
    state: WorkflowState, dependencies: WorkflowDependencies
) -> dict[str, Any]:
    """Pause for explicit confirmation, then execute/cancel the pending call."""

    pending = state.get("pending_ticket") or {}
    decision = interrupt(dict(pending))
    if not isinstance(decision, dict):
        raise ValueError("ticket confirmation must be an object")
    requested = str(decision.get("tool_call_id", ""))
    expected = str(state.get("pending_tool_call_id", ""))
    choice = decision.get("decision")
    if requested != expected or choice not in {"confirm", "cancel"}:
        raise ValueError("ticket confirmation does not match the pending call")
    if dependencies.ticket_confirmation_runner is None:
        raise RuntimeError("ticket confirmation runner is not configured")
    call = {
        "id": expected,
        "name": "create_ticket",
        "args": dict(pending.get("args") or {}),
    }
    result = await _resolve(
        dependencies.ticket_confirmation_runner(
            state=state,
            tool_call=call,
            confirmation={"decision": choice, "tool_call_id": requested},
        )
    )
    result_message = result if isinstance(result, ToolMessage) else ToolMessage(
        content=str(getattr(result, "content", result)), tool_call_id=expected
    )
    # Confirmation runs outside the regular agent loop, so it does not pass
    # through ChatService._run_agent's event adapter. Emit the same public
    # tool-result event here so ticket-resume has a consistent SSE contract.
    get_stream_writer()({
        "kind": "tool_result",
        "tool": "create_ticket",
        "result": result_message.content,
    })
    if choice == "confirm":
        existing_model = list(state.get("model_context_messages") or state.get("messages", []))
        updated_model = _ensure_ticket_tool_context(existing_model, call, result_message)
        ticket_match = re.search(r"TK\d{11}", str(result_message.content or ""))
        ticket_no = ticket_match.group(0) if ticket_match else ""
        execution = result_message.additional_kwargs.get("tool_execution") or {}
        if execution.get("status") not in {None, "成功"} or not ticket_no:
            response = "工单未确认创建成功，请勿重复提交；请联系人工核实。"
            return {
                "messages": [result_message], "model_context_messages": updated_model,
                "pending_ticket": None, "pending_tool_call_id": None, "ticket_draft": None,
                "ticket_decision": "confirm", "response_text": response,
                "terminal_reason": "ticket_failed",
                "workflow_events": _stage(state, "ticket_confirmation", status="failed"),
            }
        response = (
            f"\u5de5\u5355\u5df2\u63d0\u4ea4\u6210\u529f\uff0c\u5de5\u5355\u53f7\uff1a{ticket_no}"
            if ticket_no
            else "\u5de5\u5355\u5df2\u63d0\u4ea4\u6210\u529f\uff0c\u8bf7\u4fdd\u7559\u672c\u6b21\u5bf9\u8bdd\u4ee5\u4fbf\u67e5\u8be2\u8fdb\u5ea6\u3002"
        )
        return {
            "messages": [result_message],
            "model_context_messages": updated_model,
            "pending_ticket": None,
            "ticket_draft": None,
            "pending_tool_call_id": None,
            "ticket_decision": "confirm",
            "response_text": response,
            "terminal_reason": "ticket_confirmed",
            "workflow_events": _stage(state, "ticket_confirmation", status="confirmed"),
        }
    return {
        "messages": [result_message],
        "ticket_draft": None,
        "pending_ticket": None,
        "pending_tool_call_id": None,
        "ticket_decision": "cancel",
        "response_text": "已取消建工单，本次不会创建工单。",
        "terminal_reason": "ticket_cancelled",
        "workflow_events": _stage(state, "ticket_confirmation", status="cancelled"),
    }


async def log_event(
    state: WorkflowState, dependencies: WorkflowDependencies
) -> dict[str, Any]:
    events = _stage(state, "log_event", status="complete")
    previous_boundary = max(
        (
            index
            for index, event in enumerate(state.get("workflow_events", []))
            if event.get("stage") == "log_event"
        ),
        default=-1,
    )
    current_turn_events = events[previous_boundary + 1 :]
    if dependencies.event_logger is not None:
        for event in current_turn_events:
            try:
                await _resolve(dependencies.event_logger(event))
            except Exception:
                logger.error("workflow_event_log_failed stage=%s", event.get("stage"))
    return {"workflow_events": events}
