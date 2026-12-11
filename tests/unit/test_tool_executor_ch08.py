import asyncio

import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.database import Base
from app.models.db_models import Conversation, ToolAuditLog
from app.services.tool_executor import ToolExecutor
from app.tools.registry import ToolRegistry
from app.tools.spec import ToolSpec


@pytest_asyncio.fixture
async def db_session():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        yield session
    await engine.dispose()


@pytest_asyncio.fixture
async def conversation(db_session):
    row = Conversation(session_id="tool-executor-ch08", status="active")
    db_session.add(row)
    await db_session.commit()
    await db_session.refresh(row)
    return row


@pytest_asyncio.fixture
async def executor(db_session):
    from app.tools.setup import setup_tools

    setup_tools()
    from app.tools.registry import tool_registry

    return ToolExecutor(db_session, tool_registry)


@pytest.mark.asyncio
async def test_missing_required_argument_is_tool_result_and_audited(executor, conversation, db_session):
    result = await executor.execute_tool_call(
        {"name": "query_order", "args": {}, "id": "bad-1"}, conversation.id
    )
    assert "order_id" in result.content
    audit = await db_session.scalar(
        select(ToolAuditLog).where(ToolAuditLog.tool_call_id == "bad-1")
    )
    assert audit.status == "校验拦下"


@pytest.mark.asyncio
async def test_write_tool_without_confirmation_is_rejected(executor, conversation, db_session):
    result = await executor.execute_tool_call(
        {
            "name": "create_ticket",
            "args": {"description": "x", "ticket_type": "other"},
            "id": "no-confirm",
        },
        conversation.id,
    )
    assert "确认" in result.content
    audit = await db_session.scalar(
        select(ToolAuditLog).where(ToolAuditLog.tool_call_id == "no-confirm")
    )
    assert audit.status == "权限拒绝"


@pytest.mark.asyncio
async def test_read_timeout_retries_but_write_timeout_does_not(db_session, conversation):
    registry = ToolRegistry()

    class FakeTool:
        def __init__(self, name, schema, calls_before_success=None):
            self.name = name
            self.description = name
            self.args_schema = None
            self.calls = 0
            self.calls_before_success = calls_before_success

        async def ainvoke(self, _args):
            self.calls += 1
            if self.calls_before_success is None or self.calls <= self.calls_before_success:
                raise asyncio.TimeoutError()
            return "ok"

    read_tool = FakeTool("query_order", {})
    write_tool = FakeTool("create_ticket", {}, calls_before_success=None)
    registry.register(ToolSpec("query_order", "order", {"type": "object"}, "builtin", None, "read", read_tool))
    registry.register(ToolSpec("create_ticket", "ticket", {"type": "object"}, "builtin", None, "write", write_tool))
    executor = ToolExecutor(db_session, registry)
    executor.TIMEOUT_SECONDS = 0.01
    executor.RETRY_DELAY_SECONDS = 0

    executor.register_pending_confirmation(conversation.id, "write-once")
    await executor.execute_tool_call(
        {"name": "query_order", "args": {}, "id": "read-retry"}, conversation.id
    )
    await executor.execute_tool_call(
        {"name": "create_ticket", "args": {}, "id": "write-once"},
        conversation.id,
        confirmation={"decision": "confirm", "tool_call_id": "write-once"},
    )
    assert read_tool.calls == 2
    assert write_tool.calls == 1


@pytest.mark.asyncio
async def test_empty_read_result_is_success_without_retry(db_session, conversation):
    registry = ToolRegistry()

    class EmptyTool:
        name = "empty_read"
        description = "empty read"
        args_schema = None

        def __init__(self):
            self.calls = 0

        async def ainvoke(self, _args):
            self.calls += 1
            return None

    tool = EmptyTool()
    registry.register(ToolSpec("empty_read", "empty", {"type": "object"}, "builtin", None, "read", tool))
    executor = ToolExecutor(db_session, registry)
    result = await executor.execute_tool_call(
        {"name": "empty_read", "args": {}, "id": "empty"}, conversation.id
    )
    audit = await db_session.scalar(select(ToolAuditLog).where(ToolAuditLog.tool_call_id == "empty"))
    assert tool.calls == 1
    assert "没有查询到" in result.content
    assert audit.status == "成功"


@pytest.mark.asyncio
async def test_confirmation_requires_pending_binding_and_is_one_shot(db_session, conversation):
    registry = ToolRegistry()

    class WriteTool:
        name = "create_ticket"
        description = "write"
        args_schema = None

        def __init__(self):
            self.calls = 0

        async def ainvoke(self, _args):
            self.calls += 1
            return {"status": "resolved", "secret": "do-not-show"}

    tool = WriteTool()
    registry.register(ToolSpec("create_ticket", "write", {"type": "object"}, "builtin", None, "write", tool))
    executor = ToolExecutor(db_session, registry)
    call = {"name": "create_ticket", "args": {}, "id": "bound"}

    rejected = await executor.execute_tool_call(
        call, conversation.id, confirmation={"decision": "confirm", "tool_call_id": "bound"}
    )
    assert rejected.additional_kwargs["tool_execution"]["status"] == "权限拒绝"
    executor.register_pending_confirmation(conversation.id, "bound")
    accepted = await executor.execute_tool_call(
        call, conversation.id, confirmation={"decision": "confirm", "tool_call_id": "bound"}
    )
    replay = await executor.execute_tool_call(
        call, conversation.id, confirmation={"decision": "confirm", "tool_call_id": "bound"}
    )
    assert tool.calls == 1
    assert replay.additional_kwargs["tool_execution"]["status"] == "权限拒绝"
    assert "secret" not in accepted.content


@pytest.mark.asyncio
async def test_malformed_args_are_validation_failures_and_not_coerced(executor, conversation, db_session):
    for value, call_id in [([], "bad-list"), ("bad", "bad-string"), (None, "bad-null")]:
        result = await executor.execute_tool_call(
            {"name": "query_order", "args": value, "id": call_id}, conversation.id
        )
        audit = await db_session.scalar(select(ToolAuditLog).where(ToolAuditLog.tool_call_id == call_id))
        assert "校验" in result.content
        assert audit.status == "校验拦下"


@pytest.mark.asyncio
async def test_known_result_formatter_drops_internal_fields_and_maps_codes(db_session, conversation):
    registry = ToolRegistry()

    class ResultTool:
        name = "query_order"
        description = "order"
        args_schema = None

        async def ainvoke(self, _args):
            return {"order_id": "ORD001", "status": "shipped", "internal": "secret"}

    tool = ResultTool()
    registry.register(ToolSpec("query_order", "order", {"type": "object"}, "builtin", None, "read", tool))
    executor = ToolExecutor(db_session, registry)
    result = await executor.execute_tool_call(
        {"name": "query_order", "args": {}, "id": "safe-format"}, conversation.id
    )
    assert "订单号" in result.content
    assert "internal" not in result.content
    assert "secret" not in result.content
    nested = ToolExecutor._format_result(
        "query_faq",
        {"evidence": [{"answer": "公开", "secret": "隐藏"}]},
    )
    assert "公开" in nested
    assert "隐藏" not in nested

    logistics = ToolExecutor._format_result(
        "query_logistics",
        [{"tracking_no": "SF1", "courier": "顺丰", "current_location": "上海", "status": "in_transit", "status_text": "运输中", "order_id": "ORD001", "secret": "隐藏"}],
    )
    assert '"tracking_no": "SF1"' in logistics
    assert '"status": "运输中"' in logistics
    assert "secret" not in logistics

    mcp_logistics = ToolExecutor._format_result(
        "query_logistics",
        [{
            "type": "text",
            "text": '{"order_id":"ORD001","tracking_no":"SF1","courier":"Carrier","current_location":"Shanghai","status":"in_transit","secret":"hidden"}',
        }],
    )
    assert "SF1" in mcp_logistics
    assert "Shanghai" in mcp_logistics
    assert "hidden" not in mcp_logistics

    warranty = ToolExecutor._format_result(
        "query_warranty",
        [{
            "type": "text",
            "text": '{"order_id":"ORD001","warranty_period":"2 years","warranty_status":"active","status_text":"covered","coverage":"repair","secret":"hidden"}',
        }],
    )
    assert "2 years" in warranty
    assert "covered" in warranty
    assert "hidden" not in warranty

    return_progress = ToolExecutor._format_result(
        "query_return_progress",
        [{
            "type": "text",
            "text": '{"order_id":"ORD001","return_status":"reviewing","status_text":"under review","refund_method":"original payment","secret":"hidden"}',
        }],
    )
    assert "reviewing" in return_progress
    assert "under review" in return_progress
    assert "hidden" not in return_progress


@pytest.mark.asyncio
async def test_unlisted_mcp_write_is_policy_denied_without_invocation(db_session, conversation):
    registry = ToolRegistry()

    class McpWrite:
        name = "mcp_write"
        description = "write"
        args_schema = None

        def __init__(self):
            self.calls = 0

        async def ainvoke(self, _args):
            self.calls += 1
            return "must not run"

    tool = McpWrite()
    registry.register(ToolSpec("mcp_write", "write", {"type": "object"}, "mcp", "server", "write", tool))
    executor = ToolExecutor(db_session, registry)
    result = await executor.execute_tool_call(
        {"name": "mcp_write", "args": {}, "id": "mcp-write"}, conversation.id
    )
    audit = await db_session.scalar(select(ToolAuditLog).where(ToolAuditLog.tool_call_id == "mcp-write"))
    assert tool.calls == 0
    assert result.additional_kwargs["tool_execution"]["status"] == "权限拒绝"
    assert audit.status == "权限拒绝"


@pytest.mark.asyncio
async def test_pending_confirmation_is_shared_across_executor_instances(db_session, conversation):
    registry = ToolRegistry()

    class WriteTool:
        name = "create_ticket"
        description = "write"
        args_schema = None
        calls = 0

        async def ainvoke(self, _args):
            self.calls += 1
            return "工单已创建，工单号：TK20261015001"

    tool = WriteTool()
    registry.register(ToolSpec("create_ticket", "write", {"type": "object"}, "builtin", None, "write", tool))
    first = ToolExecutor(db_session, registry)
    second = ToolExecutor(db_session, registry)
    first.register_pending_confirmation(conversation.id, "shared")
    accepted = await second.execute_tool_call(
        {"name": "create_ticket", "args": {}, "id": "shared"}, conversation.id,
        confirmation={"decision": "confirm", "tool_call_id": "shared"},
    )
    replay = await first.execute_tool_call(
        {"name": "create_ticket", "args": {}, "id": "shared"}, conversation.id,
        confirmation={"decision": "confirm", "tool_call_id": "shared"},
    )
    assert "TK" in accepted.content
    assert replay.additional_kwargs["tool_execution"]["status"] == "权限拒绝"
    assert tool.calls == 1
