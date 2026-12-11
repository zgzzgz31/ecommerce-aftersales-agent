"""Deterministic chapter 8 acceptance coverage.

The MCP network and model are faked at their boundaries.  Registry refresh,
schema validation, audit persistence, retries, and the LangGraph confirmation
interrupt all use the production implementations.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
import pytest_asyncio
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models.db_models import Conversation, Ticket, ToolAuditLog
from app.services.tool_executor import (
    AUDIT_PERMISSION,
    AUDIT_SUCCESS,
    AUDIT_TIMEOUT,
    AUDIT_VALIDATION,
    ToolExecutor,
)
from app.tools.mcp_client import McpToolManager
from app.tools.registry import ToolRegistry, tool_registry
from app.tools.setup import setup_tools
from app.tools.spec import ToolSpec
from app.workflow.agent_loop import AgentResult
from app.workflow.graph import build_workflow_graph
from app.workflow.nodes import WorkflowDependencies
from app.workflow.state import create_initial_state


class FakeMcpTool:
    name = "query_logistics"
    description = "Look up delivery status."
    args_schema = None

    def __init__(self):
        self.calls: list[dict] = []

    async def ainvoke(self, args):
        self.calls.append(dict(args))
        return {"order_id": args["order_id"], "status": "in_transit", "tracking_no": "SF-CH08"}


class FakeMcpClient:
    def __init__(self, tool):
        self.tool = tool

    async def get_tools(self, *, server_name):
        assert server_name == "logistics"
        return [self.tool]


@pytest_asyncio.fixture
async def acceptance_db():
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    yield factory
    await engine.dispose()


@pytest_asyncio.fixture
async def conversation(acceptance_db):
    async with acceptance_db() as session:
        row = Conversation(session_id="ch08-acceptance", user_id="acceptance")
        session.add(row)
        await session.commit()
        await session.refresh(row)
        yield row.id


@pytest.fixture(autouse=True)
def reset_builtin_registry():
    tool_registry.clear()
    setup_tools()
    yield
    tool_registry.clear()


@pytest.mark.asyncio
async def test_mcp_refresh_marks_logistics_source_and_executor_audits(acceptance_db, conversation):
    tool = FakeMcpTool()
    registry = ToolRegistry()
    report = await McpToolManager(
        client=FakeMcpClient(tool), server_configs={"logistics": {}}, timeout=1
    ).refresh(registry)
    assert report.loaded_servers == ["logistics"]
    spec = registry.get_spec("query_logistics")
    assert spec is not None and spec.source == "mcp" and spec.mcp_server == "logistics"

    async with acceptance_db() as session:
        executor = ToolExecutor(session, registry)
        result = await executor.execute_tool_call(
            {"name": "query_logistics", "id": "mcp-lookup", "args": {"order_id": "ORD001"}},
            conversation,
        )
        audit = await session.scalar(
            select(ToolAuditLog).where(ToolAuditLog.tool_call_id == "mcp-lookup")
        )
        assert "ORD001" in result.content
        assert tool.calls == [{"order_id": "ORD001"}]
        assert audit.tool_source == "mcp"
        assert audit.mcp_server == "logistics"
        assert audit.arguments == {"order_id": "ORD001"}
        assert audit.status == AUDIT_SUCCESS
        assert audit.duration_ms >= 0


@pytest.mark.asyncio
async def test_schema_validation_is_audited_without_invoking_tool(acceptance_db, conversation):
    tool = FakeMcpTool()
    registry = ToolRegistry()
    registry.register(
        ToolSpec(
            "query_logistics",
            "delivery",
            {"type": "object", "properties": {"order_id": {"type": "string"}}, "required": ["order_id"]},
            "mcp",
            "logistics",
            "read",
            tool,
        )
    )
    async with acceptance_db() as session:
        result = await ToolExecutor(session, registry).execute_tool_call(
            {"name": "query_logistics", "id": "bad-schema", "args": {}}, conversation
        )
        audit = await session.scalar(select(ToolAuditLog).where(ToolAuditLog.tool_call_id == "bad-schema"))
        assert "order_id" in result.content
        assert tool.calls == []
        assert audit.status == AUDIT_VALIDATION


@pytest.mark.asyncio
async def test_read_timeout_retries_once_but_write_timeout_is_not_retried(acceptance_db, conversation):
    class TimeoutTool:
        def __init__(self, name, access, succeeds_on=None):
            self.name, self.description, self.args_schema = name, name, None
            self.access, self.succeeds_on, self.calls = access, succeeds_on, 0

        async def ainvoke(self, _args):
            self.calls += 1
            if self.succeeds_on is None or self.calls < self.succeeds_on:
                raise asyncio.TimeoutError()
            return {"status": "ok"}

    read = TimeoutTool("query_order", "read", succeeds_on=2)
    write = TimeoutTool("create_ticket", "write")
    registry = ToolRegistry()
    registry.register(ToolSpec("query_order", "order", {"type": "object"}, "builtin", None, "read", read))
    registry.register(ToolSpec("create_ticket", "ticket", {"type": "object"}, "builtin", None, "write", write))
    async with acceptance_db() as session:
        executor = ToolExecutor(session, registry)
        executor.TIMEOUT_SECONDS = 0.01
        executor.RETRY_DELAY_SECONDS = 0
        await executor.execute_tool_call({"name": "query_order", "id": "read-timeout", "args": {}}, conversation)
        executor.register_pending_confirmation(conversation, "write-timeout")
        await executor.execute_tool_call(
            {"name": "create_ticket", "id": "write-timeout", "args": {}}, conversation,
            confirmation={"decision": "confirm", "tool_call_id": "write-timeout"},
        )
        audits = (await session.scalars(select(ToolAuditLog).order_by(ToolAuditLog.id))).all()
        assert read.calls == 2 and write.calls == 1
        assert audits[0].retry_count == 1 and audits[0].status == AUDIT_SUCCESS
        assert audits[1].retry_count == 0 and audits[1].status == AUDIT_TIMEOUT


def _graph_dependencies(executor, *, decision_calls):
    class Classifier:
        async def classify(self, _message):
            return SimpleNamespace(intent="order", confidence=1.0)

    async def runner(*, state, model):
        if state.get("ticket_decision") == "confirm":
            return AgentResult("created", [*state["messages"], AIMessage(content="created")], 1, 1, "answer")
        call = {"name": "create_ticket", "id": "accept-ticket-1", "args": {"description": "broken", "ticket_type": "complaint"}}
        return AgentResult("", [*state["messages"], AIMessage(content="", tool_calls=[call])], 1, 1, "ticket_pending", call)

    async def confirm_runner(*, state, tool_call, confirmation):
        decision_calls.append(confirmation)
        return await executor.execute_tool_call(tool_call, state["conversation_id"], confirmation=confirmation)

    return WorkflowDependencies(
        classifier=Classifier(), retrieval_service_factory=lambda: None, agent_runner=runner,
        low_confidence_repository=None, model=None, event_logger=None,
        ticket_confirmation_runner=confirm_runner,
    )


@pytest.mark.asyncio
async def test_graph_ticket_preview_confirm_persists_ticket_and_audit(acceptance_db, conversation):
    async with acceptance_db() as session:
        executor = ToolExecutor(session, tool_registry)
        calls = []
        graph = build_workflow_graph(_graph_dependencies(executor, decision_calls=calls), MemorySaver())
        state = create_initial_state(session_id="ch08-confirm", conversation_id=conversation, raw_message="make ticket, ticket_type: complaint, description: broken")
        state["messages"] = [HumanMessage(content="make ticket, ticket_type: complaint, description: broken")]
        config = {"configurable": {"thread_id": "ch08-confirm"}}
        events = [event async for event in graph.astream(state, config=config, stream_mode=["updates"], version="v2")]
        preview = next(event["data"]["__interrupt__"][0].value for event in events if "__interrupt__" in event["data"])
        assert preview["kind"] == "ticket_preview"
        executor.register_pending_confirmation(conversation, preview["tool_call_id"])
        _ = [event async for event in graph.astream(Command(resume={"decision": "confirm", "tool_call_id": preview["tool_call_id"]}), config=config, stream_mode=["updates"], version="v2")]
        await session.commit()
        assert len(calls) == 1
        assert (await session.scalar(select(func.count(Ticket.id)))) == 1
        audit = await session.scalar(select(ToolAuditLog).where(ToolAuditLog.tool_call_id == preview["tool_call_id"]))
        assert audit.status == AUDIT_SUCCESS


@pytest.mark.asyncio
async def test_graph_ticket_cancel_denies_write_audit_and_invalid_resume_is_rejected(acceptance_db, conversation):
    async with acceptance_db() as session:
        executor = ToolExecutor(session, tool_registry)
        calls = []
        graph = build_workflow_graph(_graph_dependencies(executor, decision_calls=calls), MemorySaver())
        state = create_initial_state(session_id="ch08-cancel", conversation_id=conversation, raw_message="make ticket, ticket_type: complaint, description: broken")
        state["messages"] = [HumanMessage(content="make ticket, ticket_type: complaint, description: broken")]
        config = {"configurable": {"thread_id": "ch08-cancel"}}
        events = [event async for event in graph.astream(state, config=config, stream_mode=["updates"], version="v2")]
        preview = next(event["data"]["__interrupt__"][0].value for event in events if "__interrupt__" in event["data"])
        executor.register_pending_confirmation(conversation, preview["tool_call_id"])
        _ = [event async for event in graph.astream(Command(resume={"decision": "cancel", "tool_call_id": preview["tool_call_id"]}), config=config, stream_mode=["updates"], version="v2")]
        await session.commit()
        assert len(calls) == 1
        assert (await session.scalar(select(func.count(Ticket.id)))) == 0
        audit = await session.scalar(select(ToolAuditLog).where(ToolAuditLog.tool_call_id == preview["tool_call_id"]))
        assert audit.status == AUDIT_PERMISSION
        replay = await executor.execute_tool_call(
            {"name": "create_ticket", "id": preview["tool_call_id"], "args": preview["args"]}, conversation,
            confirmation={"decision": "confirm", "tool_call_id": preview["tool_call_id"]},
        )
        assert replay.additional_kwargs["tool_execution"]["status"] == AUDIT_PERMISSION

        # A malformed resume is rejected by a fresh checkpoint and never
        # reaches the confirmation runner.
        bad_graph = build_workflow_graph(_graph_dependencies(executor, decision_calls=[]), MemorySaver())
        bad_state = create_initial_state(session_id="ch08-invalid", conversation_id=conversation, raw_message="make ticket, ticket_type: complaint, description: broken")
        bad_state["messages"] = [HumanMessage(content="make ticket, ticket_type: complaint, description: broken")]
        bad_config = {"configurable": {"thread_id": "ch08-invalid"}}
        bad_events = [event async for event in bad_graph.astream(bad_state, config=bad_config, stream_mode=["updates"], version="v2")]
        bad_preview = next(event["data"]["__interrupt__"][0].value for event in bad_events if "__interrupt__" in event["data"])
        with pytest.raises(ValueError, match="does not match"):
            _ = [event async for event in bad_graph.astream(Command(resume={"decision": "cancel", "tool_call_id": "wrong"}), config=bad_config, stream_mode=["updates"], version="v2")]
        assert bad_preview["tool_call_id"] != "wrong"
