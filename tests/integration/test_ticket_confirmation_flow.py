from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models.db_models import Conversation, Ticket, ToolAuditLog
from app.services.tool_executor import ToolExecutor
from app.tools.setup import setup_tools
from app.workflow.agent_loop import AgentResult
from app.workflow.graph import build_workflow_graph
from app.workflow.nodes import WorkflowDependencies
from app.workflow.nodes import _ensure_ticket_tool_context
from app.workflow.state import create_initial_state


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["confirm", "cancel"])
async def test_ticket_confirmation_flow_writes_only_on_confirm(decision):
    tickets = []
    audits = []
    agent_calls = []

    class Classifier:
        async def classify(self, _message):
            return SimpleNamespace(intent="order", confidence=1.0)

    async def runner(*, state, model):
        agent_calls.append(state.get("ticket_decision"))
        if state.get("ticket_decision") == "confirm":
            return AgentResult("created", [*state["messages"], AIMessage(content="created")], 1, 1, "answer")
        call = {"name": "create_ticket", "id": "tc-flow", "args": {"description": "issue", "ticket_type": "complaint"}}
        return AgentResult("", [*state["messages"], AIMessage(content="", tool_calls=[call])], 1, 1, "ticket_pending", call)

    async def confirm_runner(*, state, tool_call, confirmation):
        audits.append(confirmation)
        if confirmation["decision"] == "confirm":
            tickets.append(tool_call["id"])
            return ToolMessage(content="TK20261015001", tool_call_id=tool_call["id"])
        return ToolMessage(content="permission denied", tool_call_id=tool_call["id"])

    deps = WorkflowDependencies(
        classifier=Classifier(), retrieval_service_factory=lambda: None, agent_runner=runner,
        low_confidence_repository=None, model=None, event_logger=None,
        ticket_confirmation_runner=confirm_runner,
    )
    graph = build_workflow_graph(deps, MemorySaver())
    state = create_initial_state(session_id="ticket-flow", conversation_id=9, raw_message="make ticket, ticket_type: complaint, description: broken")
    state["messages"] = [HumanMessage(content="make ticket")]
    config = {"configurable": {"thread_id": "ticket-flow"}}
    _ = [event async for event in graph.astream(state, config=config, stream_mode=["updates"], version="v2")]
    call_id = (await graph.aget_state(config)).values["pending_tool_call_id"]
    resumed = [event async for event in graph.astream(Command(resume={"decision": decision, "tool_call_id": call_id}), config=config, stream_mode=["updates"], version="v2")]

    assert len(tickets) == (1 if decision == "confirm" else 0)
    assert audits == [{"decision": decision, "tool_call_id": call_id}]
    if decision == "confirm":
        assert agent_calls == []
        assert any("TK20261015001" in str(event) for event in resumed)


@pytest.mark.asyncio
async def test_real_tool_executor_cancel_audits_and_confirm_consumes_slot():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as db:
        conversation = Conversation(session_id="real-ticket-flow", status="active")
        db.add(conversation)
        await db.commit()
        await db.refresh(conversation)
        setup_tools()
        executor = ToolExecutor(db, __import__("app.tools.registry", fromlist=["tool_registry"]).tool_registry)
        call = {"name": "create_ticket", "id": "real-ticket-1", "args": {"description": "issue", "ticket_type": "complaint"}}

        executor.register_pending_confirmation(conversation.id, call["id"])
        cancelled = await executor.execute_tool_call(
            call,
            conversation.id,
            confirmation={"decision": "cancel", "tool_call_id": call["id"]},
        )
        assert cancelled.additional_kwargs["tool_execution"]["status"] == "权限拒绝"
        assert await db.scalar(select(func.count(Ticket.id))) == 0
        cancel_audit = await db.scalar(select(ToolAuditLog).where(ToolAuditLog.tool_call_id == call["id"]).order_by(ToolAuditLog.id.desc()))
        assert cancel_audit.status == "权限拒绝"

        executor.register_pending_confirmation(conversation.id, call["id"])
        created = await executor.execute_tool_call(
            call,
            conversation.id,
            confirmation={"decision": "confirm", "tool_call_id": call["id"]},
        )
        assert created.additional_kwargs["tool_execution"]["status"] == "成功"
        assert await db.scalar(select(func.count(Ticket.id))) == 1
        replay = await executor.execute_tool_call(
            call,
            conversation.id,
            confirmation={"decision": "confirm", "tool_call_id": call["id"]},
        )
        assert replay.additional_kwargs["tool_execution"]["status"] == "权限拒绝"
    await engine.dispose()


def test_ticket_confirmation_preserves_ai_tool_call_before_tool_result():
    call = {
        "id": "tc-message-order",
        "name": "create_ticket",
        "args": {"description": "商品损坏", "ticket_type": "technical"},
    }
    result_message = ToolMessage(content="TK20261016001", tool_call_id=call["id"])

    model_messages = _ensure_ticket_tool_context(
        [HumanMessage(content="帮我创建工单")], call, result_message
    )
    assert isinstance(model_messages[-2], AIMessage)
    assert model_messages[-2].tool_calls[0]["id"] == "tc-message-order"
    assert isinstance(model_messages[-1], ToolMessage)
