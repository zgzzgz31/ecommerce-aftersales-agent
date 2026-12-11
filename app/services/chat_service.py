"""Chat service backed by the persistent LangGraph customer workflow."""

from __future__ import annotations

import asyncio
import json
import logging
from contextvars import ContextVar
from dataclasses import dataclass, replace
from datetime import datetime
from uuid import uuid4
from typing import Any, AsyncIterator

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.config import get_stream_writer
from langgraph.types import Command
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.knowledge.query_understanding import QueryUnderstandingService
from app.knowledge.retrieval import RetrievalService
from app.knowledge.runtime_client import KnowledgeRuntimeClient
from app.knowledge.schemas import KnowledgeToolResult
from app.prompts import get_system_message
from app.repositories.conversation_repo import ConversationRepository
from app.repositories.low_confidence_repo import LowConfidenceRepository
from app.repositories.message_repo import MessageRepository
from app.repositories.conversation_summary_repo import ConversationSummaryRepository
from app.models.db_models import Conversation
from app.services.history_manager import MessageHistoryManager
from app.services.context_manager import ContextManager
from app.services.context_types import ContextBoundaries, ContextLimits, ContextMessage, ContextProjection
from app.services.summary_service import SummaryService
from app.services.token_budget import ContextBudgetCalculator, TokenEstimator
from app.services.context_observability import log_context
from app.services.tool_executor import ToolExecutor
from app.tools.registry import tool_registry
from app.tools.setup import setup_tools
from app.tools.mcp_client import McpToolManager, create_mcp_client
from app.workflow.agent_loop import run_bare_agent, AgentResult
from app.workflow.checkpointer import create_checkpointer
from app.services.conversation_lifecycle import conversation_operation
from app.workflow.business_inputs import explicit_ticket_request, explicit_return_progress, order_ids, general_return_inquiry, return_inquiry_text
from app.workflow.refund_context import REFUND_GUIDANCE, RETURN_HOWTO_GUIDANCE, refund_user_conditions
from app.workflow.demo_orders import get_demo_order
from app.workflow.graph import build_workflow_graph, runtime_config
from app.workflow.nodes import WorkflowDependencies
from app.workflow.query_expansion import QueryExpansionService
from app.workflow.state import AgentLimits, create_initial_state
from app.workflow.tool_adapter import adapt_tool_executor
from app.workflow.understanding import UnderstandingService
from app.knowledge.generation_control import (
    KnowledgeGenerationController,
    format_evidence_for_prompt,
)


logger = logging.getLogger(__name__)


def _checkpoint_user_message_id(state: dict[str, Any]) -> int | None:
    for message in reversed(state.get("messages") or []):
        message_id = str(getattr(message, "id", "") or "")
        if message_id.startswith("db-message-"):
            try:
                return int(message_id.removeprefix("db-message-"))
            except ValueError:
                return None
    return None


@dataclass(frozen=True)
class _RequestContext:
    db: AsyncSession
    low_confidence_repository: LowConfidenceRepository
    conversation_id: int


class _RequestRetrievalService:
    """Create and close the knowledge runtime client within one query."""

    def __init__(self, db: AsyncSession, service: "ChatService"):
        self.db = db
        self.service = service

    async def query(self, message: str) -> KnowledgeToolResult:
        async with KnowledgeRuntimeClient(
            settings.knowledge_runtime_url,
            settings.knowledge_runtime_timeout_seconds,
        ) as runtime:
            result = await RetrievalService(
                session=self.db,
                runtime=runtime,
                understanding=QueryUnderstandingService(),
                dense_top_k=settings.knowledge_dense_top_k,
                bm25_top_k=settings.knowledge_bm25_top_k,
                top_k=settings.knowledge_rerank_top_k,
                min_score=settings.knowledge_rerank_min_score,
            ).query(message)
        request = self.service._request_context.get()
        if result.status != "ok" or not result.evidence or request is None:
            return result
        decision = await KnowledgeGenerationController(
            getattr(self.service, "self_check_model", self.service.model),
            request.low_confidence_repository,
        ).decide(
            raw_question=message,
            conversation_id=request.conversation_id,
            knowledge_results=[result.model_dump_json()],
        )
        if decision.kind != "answer":
            return KnowledgeToolResult(
                status="low_confidence",
                canonical_query=result.canonical_query,
                reason=f"self_check:{decision.reason}",
                evidence=result.evidence,
            )
        return result.model_copy(update={"evidence": list(decision.evidence)})


class _CurrentLowConfidenceRepository:
    """Resolve repository writes from the active request context."""

    def __init__(self, context: ContextVar[_RequestContext | None]):
        self.context = context

    async def add(self, **row: Any) -> Any:
        request = self.context.get()
        if request is None:
            raise RuntimeError("workflow request context is missing")
        return await request.low_confidence_repository.add(**row)


class ChatService:
    """Own one compiled workflow and its persistent checkpoint saver."""

    def __init__(self):
        setup_tools()
        self.mcp_tool_manager = McpToolManager(
            client=create_mcp_client(
                logistics_url=settings.mcp_logistics_url,
                after_sales_url=settings.mcp_after_sales_url,
            ) if (settings.mcp_logistics_url or settings.mcp_after_sales_url) else None,
            server_configs={
                name: {}
                for name, url in (("logistics", settings.mcp_logistics_url), ("after_sales", settings.mcp_after_sales_url))
                if url
            },
            timeout=settings.mcp_refresh_timeout_seconds,
        )
        self.history_manager = MessageHistoryManager()
        self.model = ChatOpenAI(
            model=settings.model_name,
            temperature=settings.answer_temperature,
            max_tokens=settings.max_tokens,
            streaming=True,
            base_url=settings.openai_api_base,
            api_key=settings.openai_api_key,
        )
        self.model_with_tools = self.model.bind_tools(tool_registry.get_all_tools())
        self.self_check_model = ChatOpenAI(
            model=settings.model_name,
            temperature=0,
            max_tokens=256,
            streaming=False,
            base_url=settings.openai_api_base,
            api_key=settings.openai_api_key,
        )
        self.classifier = __import__(
            "app.workflow.intent", fromlist=["IntentClassifier"]
        ).IntentClassifier()
        self.understanding_service = UnderstandingService()
        self.expansion_service = QueryExpansionService()
        self.summary_service = SummaryService()
        self._graph = None
        self._checkpointer = None
        self._graph_lock = asyncio.Lock()
        self._request_context: ContextVar[_RequestContext | None] = ContextVar(
            f"chat_request_{id(self)}", default=None
        )
        self._agent_limits = AgentLimits(
            max_steps=settings.workflow_max_agent_steps,
            max_tokens=settings.workflow_max_agent_tokens,
        )

    def _default_agent_limits(self) -> AgentLimits:
        return getattr(self, "_agent_limits", None) or AgentLimits(
            max_steps=getattr(settings, "workflow_max_agent_steps", 4),
            max_tokens=getattr(settings, "workflow_max_agent_tokens", 6000),
        )

    async def _build_context_projection(
        self,
        *,
        conversation: Conversation | Any,
        db: AsyncSession,
        current_user: str,
        evidence_text: str = "",
        system_message: SystemMessage | None = None,
    ) -> ContextProjection:
        """Load persisted history and render the bounded model/history views.

        The checkpoint state deliberately receives only the current human
        message.  This method is the database-backed source for the two
        projection channels consumed by understanding and the agent.
        """
        message_repo = MessageRepository(db)
        if hasattr(message_repo, "get_all_messages_by_conversation"):
            rows = await message_repo.get_all_messages_by_conversation(conversation.id)
        else:
            rows = await message_repo.get_messages_by_conversation(conversation.id, limit=10000)

        context_messages: list[ContextMessage] = []
        turn_index = -1
        # The current user row was just persisted by ``stream_chat``; it is
        # represented by ``current_user`` at the end of the projection, so do
        # not feed that same row into the historical layers as well.
        if rows and getattr(rows[-1], "role", None) == "user" and str(getattr(rows[-1], "content", "")) == current_user:
            rows = rows[:-1]
        for index, row in enumerate(rows):
            role = str(getattr(row, "role", ""))
            if role not in {"user", "assistant", "tool"}:
                continue
            if role == "user":
                turn_index += 1
            if turn_index < 0:
                turn_index = 0
            row_id = getattr(row, "id", None)
            if row_id is None:
                row_id = f"db-message-{index}"
            context_messages.append(
                ContextMessage(
                    id=row_id,
                    role=role,
                    content=str(getattr(row, "content", "") or ""),
                    tool_name=getattr(row, "tool_name", None),
                    turn_index=turn_index,
                )
            )

        summary_repo = ConversationSummaryRepository(db)
        try:
            summaries = await summary_repo.list_for_conversation(conversation.id)
        except Exception:
            # A lightweight test double or a partially migrated deployment may
            # not expose the append-only summary table yet. Preserve the
            # durable message history and make the degraded projection visible.
            logger.warning(
                "conversation_summary_load_failed conversation_id=%s",
                conversation.id,
                exc_info=True,
            )
            summaries = []
        estimator = TokenEstimator(
            ascii_chars_per_token=settings.tokenizer_ascii_chars_per_token,
            cjk_chars_per_token=settings.tokenizer_cjk_chars_per_token,
            json_chars_per_token=settings.tokenizer_json_chars_per_token,
        )
        system = system_message or SystemMessage(content=get_system_message())
        summary_tokens = estimator.estimate_text(
            "\n".join(str(getattr(item, "content", "") or "") for item in summaries)
        )
        calculator = ContextBudgetCalculator(
            model_context_window=settings.model_context_window,
            max_output_tokens=settings.max_output_tokens,
            context_safety_margin=settings.context_safety_margin,
            summary_layer1_ratio=settings.summary_layer1_ratio,
            estimator=estimator,
        )
        budget = calculator.calculate(
            system_tokens=estimator.estimate_messages([system]),
            current_user_tokens=estimator.estimate_text(current_user),
            evidence_tokens=estimator.estimate_text(evidence_text),
            summary_tokens=summary_tokens,
            react_peak_tokens=getattr(settings, "workflow_max_agent_tokens", 0),
        )
        limits = ContextLimits(
            history_tokens=budget.history_tokens,
            layer1_tokens=budget.layer1_tokens,
            layer2_tokens=budget.layer2_tokens,
        )
        return ContextManager(estimator=estimator).build_projection(
            system_message=system,
            messages=context_messages,
            summaries=summaries,
            current_user=current_user,
            evidence_text=evidence_text,
            boundaries=ContextBoundaries(
                summary_upto_msg_id=getattr(conversation, "summary_upto_msg_id", None),
                layer1_from_msg_id=getattr(conversation, "layer1_from_msg_id", None),
            ),
            limits=limits,
        )

    async def _load_pending_summary(
        self, conversation: Conversation, db: AsyncSession
    ) -> tuple[list[ContextMessage], int, int] | None:
        """Load the current layer-2 range before response generation."""

        summary_upto = getattr(conversation, "summary_upto_msg_id", None)
        layer1_from = getattr(conversation, "layer1_from_msg_id", None)
        rows = await MessageRepository(db).get_all_messages_by_conversation(conversation.id)
        rows = [
            row for row in rows
            if getattr(row, "role", None) in {"user", "assistant"}
            and getattr(row, "id", None) is not None
        ]
        if not rows:
            return None

        # The first release only read a pre-existing layer-1 anchor. That
        # meant a fresh conversation could never enter the summary cascade.
        # Establish the anchor from the same calibrated budget used by the
        # projection, keeping the newest complete turns raw and making the
        # older prefix eligible for one append-only summary batch.
        if (
            layer1_from is None
            or layer1_from <= 0
            or (summary_upto is not None and layer1_from <= summary_upto)
        ):
            estimator = TokenEstimator(
                ascii_chars_per_token=settings.tokenizer_ascii_chars_per_token,
                cjk_chars_per_token=settings.tokenizer_cjk_chars_per_token,
                json_chars_per_token=settings.tokenizer_json_chars_per_token,
            )
            calculator = ContextBudgetCalculator(
                model_context_window=settings.model_context_window,
                max_output_tokens=settings.max_output_tokens,
                context_safety_margin=settings.context_safety_margin,
                summary_layer1_ratio=settings.summary_layer1_ratio,
                estimator=estimator,
            )
            budget = calculator.calculate(
                system_tokens=estimator.estimate_text(get_system_message()),
                current_user_tokens=0,
                evidence_tokens=0,
                summary_tokens=estimator.estimate_text(getattr(conversation, "summary", "") or ""),
                react_peak_tokens=getattr(settings, "workflow_max_agent_tokens", 0),
            )
            groups: list[list[Any]] = []
            current: list[Any] = []
            for row in rows:
                if getattr(row, "role", None) == "user" and current:
                    groups.append(current)
                    current = []
                current.append(row)
            if current:
                groups.append(current)
            selected: list[list[Any]] = []
            used = 0
            for group in reversed(groups):
                tokens = estimator.estimate_messages(
                    [
                        HumanMessage(content=str(getattr(item, "content", "") or ""))
                        if getattr(item, "role", None) == "user"
                        else AIMessage(content=str(getattr(item, "content", "") or ""))
                        for item in group
                    ]
                )
                if selected and used + tokens > budget.layer1_tokens:
                    break
                if not selected and tokens > budget.layer1_tokens:
                    break
                selected.append(group)
                used += tokens
            if selected:
                first_recent_id = int(getattr(selected[-1][0], "id"))
                layer1_from = first_recent_id - 1
                conversation.layer1_from_msg_id = layer1_from
                await db.flush()
            else:
                return None

        if (
            layer1_from is None
            or layer1_from <= 0
            or (summary_upto is not None and layer1_from <= summary_upto)
        ):
            return None
        candidates = [
            ContextMessage(
                id=row.id,
                role=row.role,
                content=row.content,
                tool_name=getattr(row, "tool_name", None),
                turn_index=0,
            )
            for row in rows
            if row.role in {"user", "assistant"}
            and (summary_upto is None or row.id > summary_upto)
            and row.id <= layer1_from
        ]
        if not candidates:
            return None
        return candidates, int(candidates[0].id), int(candidates[-1].id)

    async def _ensure_graph(self):
        if self._graph is not None:
            return self._graph
        async with self._graph_lock:
            if self._graph is not None:
                return self._graph
            saver = self._checkpointer
            owns_saver = saver is None
            if saver is None:
                saver = await create_checkpointer(settings.workflow_checkpoint_path)
            dependencies = WorkflowDependencies(
                classifier=self.classifier,
                retrieval_service_factory=self._current_retrieval_service,
                agent_runner=self._run_agent,
                low_confidence_repository=_CurrentLowConfidenceRepository(
                    self._request_context
                ),
                model=self.model_with_tools,
                event_logger=None,
                understanding_service=getattr(
                    self, "understanding_service", UnderstandingService()
                ),
                expansion_service=getattr(
                    self, "expansion_service", QueryExpansionService()
                ),
                ticket_confirmation_runner=self._confirm_ticket,
            )
            self._workflow_dependencies = dependencies
            try:
                graph = build_workflow_graph(dependencies, checkpointer=saver)
            except BaseException:
                if owns_saver:
                    await saver.aclose()
                raise
            self._checkpointer = saver
            self._graph = graph
            return graph

    def _current_retrieval_service(self):
        request = self._request_context.get()
        if request is None:
            raise RuntimeError("workflow request context is missing")
        factory = getattr(self, "_retrieval_factory", None)
        if factory is not None:
            return factory(request.db)
        return _RequestRetrievalService(request.db, self)

    async def pending_order_selection(
        self, session_id: str, db: AsyncSession
    ) -> dict[str, Any] | None:
        """Return pending order state without creating a conversation."""
        graph = await self._ensure_graph()
        snapshot = await graph.aget_state(
            {"configurable": {"thread_id": session_id}}
        )
        values = snapshot.values or {}
        if values.get("pending_slot") != "order_id" or not values.get("pending_business_message"):
            return None
        return values

    async def return_application_context(self, session_id: str) -> dict:
        graph=await self._ensure_graph()
        return (await graph.aget_state({'configurable':{'thread_id':session_id}})).values or {}

    async def has_pending_order_selection(
        self, session_id: str, db: AsyncSession
    ) -> bool:
        return await self.pending_order_selection(session_id, db) is not None

    async def _run_agent(self, *, state, model):
        request = self._request_context.get()
        if request is None:
            raise RuntimeError("workflow request context is missing")
        executor = ToolExecutor(request.db, tool_registry)
        adapter = adapt_tool_executor(executor, state["conversation_id"])
        writer = get_stream_writer()

        focused=(order_ids(state.get('raw_message','')) or [state.get('selected_order_id')])[-1]
        if explicit_return_progress(state.get('raw_message','')) and focused and hasattr(request.db,'execute'):
            from app.services.return_application_service import find_application
            conversation=await request.db.get(Conversation,state['conversation_id'])
            application=(await find_application(request.db,conversation.user_id,focused)
                         if conversation and conversation.user_id else None)
            if application is not None and tool_registry.get_spec('query_return_progress') is not None:
                call={'name':'query_return_progress','args':{'order_id':focused},'id':f'return-progress-{uuid4().hex}'}
                writer({'kind':'tool_call','tool':call['name'],'args':call['args']})
                tool_result=await adapter.execute(call)
                writer({'kind':'tool_result','tool':call['name'],'result':tool_result.content})
                if (tool_result.additional_kwargs or {}).get('tool_execution',{}).get('status')!='成功':
                    answer='暂时未能读取退货进度，请稍后重试。'
                else:
                    answer=(f'这笔退货申请目前为 **已提交，待审核**。\n\n'
                            f'- 申请编号：**{application.application_no}**\n'
                            f'- 订单：**{application.order_id}** · {application.product}\n\n'
                            '尚未完成寄回、验货或退款，请等待审核结果。')
                writer({'kind':'answer_chunk','content':answer})
                messages=list(state.get('model_context_messages') or state.get('messages',[]))
                return AgentResult(answer,[*messages,AIMessage(content='',tool_calls=[call]),tool_result,AIMessage(content=answer)],1,0,'answer')

        async def on_event(name, event):
            if name == "tool_call":
                call = event.get("tool_call", {})
                writer(
                    {
                        "kind": "tool_call",
                        "tool": call.get("name", event.get("tool_name", "")),
                        "args": call.get("args", {}),
                    }
                )
            elif name == "tool_result":
                writer(
                    {
                        "kind": "tool_result",
                        "tool": event.get("tool_name", ""),
                        "result": event.get("result", ""),
                    }
                )
            elif name == "action_options":
                items = event.get("items") or []
                if items:
                    writer({"kind": "action_options", "items": items})
            elif name == "stop" and event.get("reason") in {
                "limit",
                "repeat",
                "tool_error",
            }:
                writer({"kind": "agent_limit", "reason": event["reason"]})

        # Ticket drafts are validated before model execution in agent_node.
        # Historical ticket prompts must never suppress a later answer.
        async def on_chunk(content: str):
            writer({"kind": "answer_chunk", "content": content})

        async def before_tool(tool_call):
            if str(tool_call.get("name", "")) != "create_ticket":
                return False
            # A model-requested ticket is paused before the executor is
            # touched.  The executor must only see this write after the
            # LangGraph interrupt receives an explicit frontend decision.
            return True

        messages = list(state.get("model_context_messages") or state.get("messages", []))
        original_context_prefix=list(messages)
        general_return=general_return_inquiry(return_inquiry_text(state.get('raw_message',''),
            state.get('history_context_messages') or state.get('messages') or []))
        if general_return:
            # Scope only this model call to the standalone FAQ. Preserve the
            # complete checkpoint history and focused order for the next turn.
            messages=[*[m for m in messages if isinstance(m,SystemMessage)],
                      HumanMessage(content=state.get('rewritten_query') or state['raw_message'])]
        user_context: list[str] = []
        knowledge_result = state.get("knowledge_result")
        if knowledge_result is not None:
            parsed = KnowledgeToolResult.model_validate(knowledge_result)
            if parsed.evidence:
                user_context.append(format_evidence_for_prompt(parsed.evidence))
        if general_return:
            user_context.append(RETURN_HOWTO_GUIDANCE)
        order_context = state.get("order_context")
        # Return writes are available only through the explicit frontend form,
        # never model-generated arguments or a replacement ticket.
        blocked_tools = {'submit_return_application'}
        if not explicit_ticket_request(str(state.get('raw_message') or '')):
            blocked_tools.add('create_ticket')
        if state.get("route") == "refund" and not any(
            marker in str(state.get("raw_message") or "")
            for marker in ("进度", "审核结果", "退款状态", "退货状态", "退款到哪", "退款到账了吗", "退款到帐了吗")
        ):
            # Eligibility and the status of an existing application are
            # different requests. Don't let mock progress invent an application.
            blocked_tools.add('query_return_progress')
            user_context.append(REFUND_GUIDANCE)
            conditions = refund_user_conditions(state)
            if conditions:
                user_context.append('当前订单的用户自述条件（非后台核验，不等于审核通过）：\n'
                                    + json.dumps(conditions, ensure_ascii=False))
        if blocked_tools:
            available_tools = tool_registry.get_all_tools()
            tools = [tool for tool in available_tools
                     if getattr(tool, 'name', '') not in blocked_tools
                     and (not general_return or getattr(tool,'name','query_faq') == 'query_faq')]
            if len(tools) != len(available_tools):
                model = self.model.bind_tools(tools)
        if order_context is not None and not general_return:
            order = {
                key: order_context[key]
                for key in ("order_id", "product", "status", "amount")
                if key in order_context
            }
            user_context.append(
                "Selected order data (trusted business data):\n"
                f"{json.dumps(order, ensure_ascii=False, sort_keys=True)}\n"
                "Use these fields to answer after-sales questions; do not guess or alter them."
            )
        if not general_return and request is not None and hasattr(request.db,'execute') and state.get('selected_order_id'):
            from app.services.return_application_service import find_application
            conversation=await request.db.get(Conversation,state['conversation_id'])
            if conversation and conversation.user_id:
                application=await find_application(request.db,conversation.user_id,state['selected_order_id'])
                if application:
                    user_context.append(f'已确认的业务记录：订单{application.order_id}的退货申请编号为{application.application_no}，状态：已提交，待审核。不得声称已经验货或退款。')
        if user_context:
            injected_text = "\n\n".join(user_context)
            if (
                messages
                and isinstance(messages[-1], HumanMessage)
                and messages[-1].additional_kwargs.get("context_projection")
            ):
                previous = messages[-1]
                messages[-1] = HumanMessage(
                    content=f"{previous.content}\n\n{injected_text}".strip(),
                    id=previous.id,
                    additional_kwargs=previous.additional_kwargs,
                )
            else:
                messages.append(
                    HumanMessage(
                        content=injected_text,
                        additional_kwargs={"context_projection": True},
                    )
                )

        # This is the final model input after evidence and selected-order data
        # have been attached.  Keep the projection log at this boundary so it
        # cannot drift from the messages sent to the ReAct loop.
        estimator = TokenEstimator(
            ascii_chars_per_token=settings.tokenizer_ascii_chars_per_token,
            cjk_chars_per_token=settings.tokenizer_cjk_chars_per_token,
            json_chars_per_token=settings.tokenizer_json_chars_per_token,
        )
        log_context(
            "model_ctx",
            messages,
            estimator,
            conversation_id=state.get("conversation_id"),
            summary_upto_msg_id=state.get("summary_upto_msg_id"),
            layer1_from_msg_id=state.get("layer1_from_msg_id"),
            log=logger,
        )

        model_input_count=len(messages)
        result = await run_bare_agent(
            messages=messages,
            model_with_tools=model,
            executor=adapter,
            limits=AgentLimits(
                max_steps=state.get("max_agent_steps", self._default_agent_limits().max_steps),
                max_tokens=state.get("max_agent_tokens", self._default_agent_limits().max_tokens),
            ),
            on_event=on_event,
            on_chunk=on_chunk,
            before_tool=before_tool,
        )
        if general_return:
            # agent_node slices new messages relative to its original input.
            # Never let the isolated model projection overwrite full history.
            result=replace(result,messages=[*original_context_prefix,*result.messages[model_input_count:]])
        if result.stop_reason != "answer":
            if result.stop_reason in {"limit", "repeat", "tool_error"}:
                writer({"kind": "agent_limit", "reason": result.stop_reason})
            writer({"kind": "answer_chunk", "content": result.answer})
        return result

    async def _confirm_ticket(self, *, state, tool_call, confirmation):
        """Execute one checkpointed ticket call through the request DB context."""
        request = self._request_context.get()
        if request is None:
            raise RuntimeError("workflow request context is missing")
        executor = ToolExecutor(request.db, tool_registry)
        executor.register_pending_confirmation(
            state["conversation_id"], str(tool_call.get("id", ""))
        )
        adapter = adapt_tool_executor(executor, state["conversation_id"])
        return await adapter.execute(tool_call, confirmation=confirmation)

    async def aclose(self) -> None:
        """Close the service-owned persistent SQLite checkpointer."""

        async with self._graph_lock:
            if self._checkpointer is not None:
                await self._checkpointer.aclose()
                self._checkpointer = None
                self._graph = None
            manager = getattr(self, "mcp_tool_manager", None)
            if manager is not None:
                await manager.close()

    async def _refresh_mcp_tools(self) -> None:
        manager = getattr(self, "mcp_tool_manager", None)
        if manager is None or not getattr(manager, "server_configs", None):
            return
        await manager.refresh(tool_registry)
        self.model_with_tools = self.model.bind_tools(tool_registry.get_all_tools())
        self._graph = None

    async def delete_conversation_state(self, conversation_id: int, session_id: str) -> None:
        await self.summary_service.cancel_conversation(conversation_id)
        saver = self._checkpointer
        owns_saver = saver is None
        if owns_saver:
            saver = await create_checkpointer(settings.workflow_checkpoint_path)
        try:
            await saver.adelete_thread(session_id)
        finally:
            if owns_saver:
                await saver.aclose()
        self.history_manager.store.pop(session_id, None)

    async def resume_ticket(self, session_id: str, decision: str, tool_call_id: str,
                            db: AsyncSession) -> AsyncIterator[dict]:
        async with conversation_operation(session_id):
            async for event in self._resume_ticket(session_id, decision, tool_call_id, db):
                yield event

    async def _resume_ticket(
        self,
        session_id: str,
        decision: str,
        tool_call_id: str,
        db: AsyncSession,
    ) -> AsyncIterator[dict]:
        """Resume a pending LangGraph ticket interrupt on the same thread."""
        if decision not in {"confirm", "cancel"}:
            yield {"type": "error", "error": "InvalidDecision", "message": "decision must be confirm or cancel"}
            return
        await self._refresh_mcp_tools()
        if not hasattr(self, "_request_context"):
            self._request_context = ContextVar(f"chat_request_{id(self)}", default=None)
        if not hasattr(self, "_graph_lock"):
            self._graph_lock = asyncio.Lock()
        graph = await self._ensure_graph()
        config = {"configurable": {"thread_id": session_id}}
        snapshot = await graph.aget_state(config)
        values = snapshot.values or {}
        pending = values.get("pending_ticket") or {}
        expected_id = str(values.get("pending_tool_call_id") or pending.get("tool_call_id") or "")
        if not expected_id or expected_id != str(tool_call_id):
            yield {"type": "error", "error": "InvalidToolCall", "message": "ticket confirmation does not match the pending call"}
            return
        conversation_id = int(values.get("conversation_id", 0))
        source_user_message_id = _checkpoint_user_message_id(values)
        if source_user_message_id is None:
            source_user = await MessageRepository(db).get_latest_user_message(conversation_id)
            source_user_message_id = getattr(source_user, "id", None)
        context_token = self._request_context.set(
            _RequestContext(
                db=db,
                low_confidence_repository=LowConfidenceRepository(db),
                conversation_id=conversation_id,
            )
        )
        full_response = ""
        interrupted = False
        try:
            async for part in graph.astream(
                Command(resume={"decision": decision, "tool_call_id": str(tool_call_id)}),
                config=runtime_config(config, str(values.get("intent") or "other"), settings),
                stream_mode=["updates", "custom"],
                version="v2",
            ):
                if part.get("type") == "custom":
                    event = part.get("data")
                    if not isinstance(event, dict):
                        continue
                    kind = event.get("kind")
                    if kind == "answer_chunk":
                        content = event.get("content")
                        if isinstance(content, str) and content:
                            full_response += content
                            yield {"type": "chunk", "content": content}
                    elif kind in {"tool_call", "tool_result", "citations", "agent_limit", "action_options"}:
                        payload = {key: value for key, value in event.items() if key != "kind"}
                        yield {"type": kind, **payload}
                    continue
                if part.get("type") != "updates":
                    continue
                data = part.get("data") or {}
                direct_interrupts = data.get("__interrupt__") if isinstance(data, dict) else None
                if direct_interrupts:
                    items = direct_interrupts if isinstance(direct_interrupts, (list, tuple)) else (direct_interrupts,)
                    for item in items:
                        preview = getattr(item, "value", item)
                        if isinstance(preview, dict):
                            interrupted = True
                            yield {"type": preview.get("kind", "interrupt"), **preview}
                    continue
                for node_update in data.values() if isinstance(data, dict) else ():
                    if not isinstance(node_update, dict):
                        continue
                    interrupts = node_update.get("__interrupt__")
                    if interrupts:
                        for item in interrupts if isinstance(interrupts, (list, tuple)) else (interrupts,):
                            preview = getattr(item, "value", item)
                            if isinstance(preview, dict):
                                interrupted = True
                                yield {"type": preview.get("kind", "interrupt"), **preview}
                        continue
                    response = node_update.get("response_text")
                    if response:
                        full_response = str(response)
                        yield {"type": "chunk", "content": full_response}
            if interrupted:
                return
            conversation_repo = ConversationRepository(db)
            message_repo = MessageRepository(db)
            conversation = await conversation_repo.get_or_create(session_id)
            final_snapshot = await graph.aget_state(config)
            evidence_snapshot = (final_snapshot.values or {}).get("evidence_snapshot")
            assistant_row = None
            if full_response:
                assistant_row = await message_repo.add_message(
                    conversation_id=conversation.id,
                    role="assistant",
                    content=full_response,
                    source_user_message_id=source_user_message_id,
                    retrieved_chunks=evidence_snapshot or None,
                )
            if hasattr(db, "commit"):
                await db.commit()
            if (final_snapshot.values or {}).get("terminal_reason") == "ticket_failed":
                yield {"type": "error", "error": "TicketExecutionFailed", "message": full_response}
                return
            yield {
                "type": "done",
                "assistant_message_id": getattr(assistant_row, "id", None),
            }
        except ValueError as exc:
            logger.info("ticket_resume_rejected: %s", exc)
            yield {"type": "error", "error": "InvalidTicketConfirmation", "message": str(exc)}
        except Exception:
            logger.error("ticket_resume_failed", exc_info=True)
            yield {"type": "error", "error": "InternalError", "message": "抱歉，服务暂时繁忙，请稍后重试"}
        finally:
            # The first item of this async generator is consumed by the route
            # before the remaining items are iterated, so the generator can be
            # resumed in a different asyncio context. Resetting the original
            # token there raises ``Token ... created in a different Context``.
            # Clearing the task-local value is safe across those boundaries.
            self._request_context.set(None)

    async def stream_chat(self, session_id: str, message: str, db: AsyncSession,
                          *, order_id: str | None = None) -> AsyncIterator[dict]:
        async with conversation_operation(session_id):
            async for event in self._stream_chat(session_id, message, db, order_id=order_id):
                yield event

    async def _stream_chat(
        self,
        session_id: str,
        message: str,
        db: AsyncSession,
        *,
        order_id: str | None = None,
    ) -> AsyncIterator[dict]:
        await self._refresh_mcp_tools()
        if not hasattr(self, "_request_context"):
            self._request_context = ContextVar(f"chat_request_{id(self)}", default=None)
        if not hasattr(self, "_graph_lock"):
            self._graph_lock = asyncio.Lock()
        if not hasattr(self, "_graph"):
            self._graph = None
        if not hasattr(self, "_checkpointer"):
            self._checkpointer = None
        if not hasattr(self, "classifier"):
            from app.workflow.intent import IntentClassifier

            self.classifier = IntentClassifier()
        conversation_repo = ConversationRepository(db)
        message_repo = MessageRepository(db)
        selected_order = get_demo_order(order_id) if order_id is not None else None
        if order_id is not None and selected_order is None:
            yield {
                "type": "error",
                "error": "InvalidOrder",
                "message": "请选择有效订单",
            }
            return

        if order_id is not None and hasattr(db, "execute"):
            existing = await db.execute(
                select(Conversation).where(Conversation.session_id == session_id)
            )
            conversation = existing.scalar_one_or_none()
            if conversation is None:
                yield {
                    "type": "error",
                    "error": "ConversationNotFound",
                    "message": "Conversation not found",
                }
                return
        else:
            conversation = await conversation_repo.get_or_create(session_id)
        summary_batch = None
        try:
            summary_batch = await self._load_pending_summary(conversation, db)
        except Exception:
            logger.warning(
                "summary_batch_load_failed conversation_id=%s", conversation.id,
                exc_info=True,
            )
        history = self.history_manager.get_session_history(session_id)
        # MessageHistoryManager is process-local. Rehydrate a fresh process
        # from the database before resolving references such as "这个能退吗".
        # This keeps workflow context intact across service restarts.
        if not history.messages and hasattr(message_repo, "get_messages_by_conversation"):
            persisted_messages = await message_repo.get_messages_by_conversation(
                conversation.id, limit=50
            )
            for persisted in persisted_messages:
                role = getattr(persisted, "role", None)
                content = getattr(persisted, "content", None)
                if not isinstance(content, str) or not content:
                    continue
                if role == "user":
                    history.add_user_message(content)
                elif role == "assistant":
                    history.add_ai_message(content)
        if order_id is None:
            user_row = await message_repo.add_message(
                conversation_id=conversation.id,
                role="user",
                content=message,
            )
        else:
            user_row = None
        source_user_message_id = getattr(user_row, "id", None)

        if order_id is None:
            state = create_initial_state(
                session_id=session_id,
                conversation_id=conversation.id,
                raw_message=message,
                agent_limits=self._default_agent_limits(),
            )
            # Keep only this turn in the reducer input; the database-backed
            # projection supplies prior context to understanding and Agent.
            state["messages"] = [
                HumanMessage(
                    content=message,
                    id=f"db-message-{getattr(user_row, 'id', f'current-{conversation.id}')}"
                )
            ]
            try:
                projection = await self._build_context_projection(
                    conversation=conversation,
                    db=db,
                    current_user=message,
                    system_message=SystemMessage(content=get_system_message()),
                )
            except Exception:
                logger.warning(
                    "context_projection_failed_safe_fallback conversation_id=%s",
                    conversation.id,
                    exc_info=True,
                )
                projection = ContextProjection(
                    history_ctx=[],
                    model_ctx=[
                        SystemMessage(content=get_system_message()),
                        HumanMessage(content=message),
                    ],
                    layer1_from_msg_id=getattr(conversation, "layer1_from_msg_id", None),
                    summary_upto_msg_id=getattr(conversation, "summary_upto_msg_id", None),
                    history_tokens=0,
                    layer1_tokens=0,
                    layer2_tokens=0,
                )
            state["history_context_messages"] = projection.history_ctx
            state["model_context_messages"] = projection.model_ctx
            state["summary_upto_msg_id"] = projection.summary_upto_msg_id
            state["layer1_from_msg_id"] = projection.layer1_from_msg_id
            estimator = TokenEstimator(
                ascii_chars_per_token=settings.tokenizer_ascii_chars_per_token,
                cjk_chars_per_token=settings.tokenizer_cjk_chars_per_token,
                json_chars_per_token=settings.tokenizer_json_chars_per_token,
            )
            # Every turn, including chitchat and refusal branches, gets a
            # history snapshot before the graph invokes understanding nodes.
            log_context(
                "history_ctx",
                projection.history_ctx,
                estimator,
                conversation_id=conversation.id,
                summary_upto_msg_id=projection.summary_upto_msg_id,
                layer1_from_msg_id=projection.layer1_from_msg_id,
                log=logger,
            )
        context_token = self._request_context.set(
            _RequestContext(
                db=db,
                low_confidence_repository=LowConfidenceRepository(db),
                conversation_id=conversation.id,
            )
        )
        full_response = ""
        interrupted = False
        seen_workflow_events = 0
        try:
            graph = await self._ensure_graph()
            config = {"configurable": {"thread_id": session_id}}
            if order_id is not None:
                pending = await self.pending_order_selection(session_id, db)
                if pending is None:
                    yield {
                        "type": "error",
                        "error": "NoPendingOrder",
                        "message": "当前会话没有待选择的订单",
                    }
                    return
                source_user_message_id = _checkpoint_user_message_id(pending) or source_user_message_id
                pending_message = pending["pending_business_message"]
                await graph.aupdate_state(
                    config,
                    {
                        "raw_message": pending_message,
                        "resolved_message": pending_message,
                        "rewritten_query": pending_message,
                        "selected_order_id": order_id,
                        "pending_slot": None,
                        "terminal_reason": None,
                        "response_text": None,
                    },
                    as_node="refund_order_slot",
                )
                graph_input = None
                trace_intent = str(pending.get("intent") or "other")
            else:
                snapshot = await graph.aget_state(config)
                previous = snapshot.values or {}
                state["ticket_draft"] = previous.get("ticket_draft")
                # Explicit user order ids always beat the last selected card.
                # Carry focus across fresh per-turn state, without old outputs.
                from app.workflow.business_inputs import order_ids
                new_ids = order_ids(message)
                state["selected_order_id"] = new_ids[-1] if new_ids else previous.get("selected_order_id")
                graph_input = state
                # A fresh turn has not been classified yet. Do not label its
                # preprocessing as "other" (or inherit the previous turn).
                trace_intent = "pending"
            async for part in graph.astream(
                graph_input,
                config=runtime_config(config, trace_intent, settings),
                stream_mode=["updates", "custom"],
                version="v2",
            ):
                if part.get("type") == "custom":
                    event = part.get("data")
                    if not isinstance(event, dict):
                        continue
                    kind = event.get("kind")
                    if kind == "answer_chunk":
                        content = event.get("content")
                        if isinstance(content, str) and content:
                            full_response += content
                            yield {"type": "chunk", "content": content}
                    elif kind in {"tool_call", "tool_result", "citations", "agent_limit", "ticket_fields", "return_form"}:
                        yield {"type": kind, **{key: value for key, value in event.items() if key != "kind"}}
                    elif kind == "action_options":
                        yield {"type": "action_options", "items": event.get("items", [])}
                    elif kind == "order_options":
                        yield {"type": "order_options", "items": event.get("items", [])}
                    continue

                if part.get("type") != "updates":
                    continue
                update_data = part.get("data") or {}
                direct_interrupts = update_data.get("__interrupt__") if isinstance(update_data, dict) else None
                if direct_interrupts:
                    items = direct_interrupts if isinstance(direct_interrupts, (list, tuple)) else (direct_interrupts,)
                    for item in items:
                        preview = getattr(item, "value", item)
                        if isinstance(preview, dict) and preview.get("kind") == "ticket_preview":
                            interrupted = True
                            yield {"type": "ticket_preview", **preview}
                    continue
                for node_update in update_data.values() if isinstance(update_data, dict) else ():
                    if isinstance(node_update, dict) and "__interrupt__" in node_update:
                        interrupts = node_update.get("__interrupt__") or ()
                        if not isinstance(interrupts, (list, tuple)):
                            interrupts = (interrupts,)
                        for item in interrupts:
                            preview = getattr(item, "value", item)
                            if isinstance(preview, dict) and preview.get("kind") == "ticket_preview":
                                interrupted = True
                                yield {"type": "ticket_preview", **preview}
                        continue
                    if not isinstance(node_update, dict):
                        continue
                    workflow_events = node_update.get("workflow_events") or []
                    for event in workflow_events[seen_workflow_events:]:
                        yield {
                            "type": "workflow_stage",
                            **{
                                key: value
                                for key, value in event.items()
                                if key in {"stage", "intent", "route", "step", "status"}
                            },
                        }
                    seen_workflow_events = max(seen_workflow_events, len(workflow_events))

                    actions = node_update.get("action_options")
                    if actions:
                        yield {"type": "action_options", "items": actions}

                    response = node_update.get("response_text")
                    if response and node_update.get("terminal_reason") != "answer":
                        full_response = str(response)
                        yield {"type": "chunk", "content": full_response}

                    reason = node_update.get("terminal_reason")
                    if reason in {"limit", "repeat", "tool_error"}:
                        yield {"type": "agent_limit", "reason": reason}

            if interrupted:
                return

            if not full_response:
                full_response = ""
            if order_id is None:
                history.add_user_message(message)
            history.add_ai_message(full_response)
            final_snapshot = await graph.aget_state(config)
            evidence_snapshot = (final_snapshot.values or {}).get("evidence_snapshot")
            assistant_row = await message_repo.add_message(
                conversation_id=conversation.id,
                role="assistant",
                content=full_response,
                source_user_message_id=source_user_message_id,
                retrieved_chunks=evidence_snapshot or None,
            )
            # Message inserts do not update the parent row automatically.
            # Keep conversation ordering current for the multi-session sidebar.
            if hasattr(conversation, "updated_at"):
                conversation.updated_at = datetime.utcnow()
            # The browser can click a workflow action as soon as it receives
            # `done`. Commit before yielding that marker so the action request
            # can see the conversation instead of racing the request cleanup.
            if hasattr(db, "commit"):
                await db.commit()
            # Schedule only after both messages are durable.  The task is
            # intentionally not awaited, so SSE completion remains independent
            # of summary-model/database latency.
            if summary_batch is not None:
                batch_messages, from_msg_id, upto_msg_id = summary_batch
                self.summary_service.schedule(
                    conversation.id,
                    messages=batch_messages,
                    from_msg_id=from_msg_id,
                    upto_msg_id=upto_msg_id,
                )
            yield {"type": "done", "assistant_message_id": assistant_row.id}
        except Exception:
            logger.error("workflow_chat_failed", exc_info=True)
            yield {
                "type": "error",
                "error": "InternalError",
                "message": "抱歉，服务暂时繁忙，请稍后重试",
            }
        finally:
            self._request_context.reset(context_token)


__all__ = ["ChatService"]
