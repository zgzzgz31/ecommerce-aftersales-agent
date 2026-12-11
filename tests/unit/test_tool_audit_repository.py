import pytest
import pytest_asyncio
from sqlalchemy import event, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.database import Base
from app.models.db_models import Conversation, ToolAuditLog
from app.repositories.tool_audit_repo import ToolAuditRepository


@pytest_asyncio.fixture
async def db_session():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        yield session
    await engine.dispose()


@pytest.mark.asyncio
async def test_audit_repository_persists_all_fields(db_session):
    row = await ToolAuditRepository(db_session).record(
        conversation_id=7,
        tool_call_id="call-1",
        tool_name="query_order",
        tool_source="builtin",
        mcp_server=None,
        arguments={"order_id": "ORD001"},
        result_summary="order ORD001 shipped",
        status="成功",
        error_message=None,
        retry_count=0,
        duration_ms=12,
    )
    assert row is not None
    assert row.tool_name == "query_order"
    assert row.arguments == {"order_id": "ORD001"}
    assert row.status == "成功"


@pytest.mark.asyncio
async def test_audit_failure_preserves_outer_transaction(db_session, caplog):
    business_row = Conversation(session_id="audit-failure-session")
    db_session.add(business_row)
    failure = RuntimeError("injected audit flush failure")

    def fail_for_audit(session, flush_context, instances):
        if any(isinstance(item, ToolAuditLog) for item in session.new):
            raise failure

    event.listen(db_session.sync_session, "before_flush", fail_for_audit)
    try:
        row = await ToolAuditRepository(db_session).record(
            conversation_id=7,
            tool_call_id="failed-call",
            tool_name="query_order",
            tool_source="builtin",
            mcp_server=None,
            arguments={"order_id": "ORD001"},
            result_summary=None,
            status="失败",
            error_message="injected",
            retry_count=0,
            duration_ms=1,
        )
    finally:
        event.remove(db_session.sync_session, "before_flush", fail_for_audit)

    assert row is None
    assert "Failed to persist tool audit log for failed-call" in caplog.text
    await db_session.commit()

    saved = await db_session.scalar(
        select(Conversation).where(Conversation.session_id == "audit-failure-session")
    )
    assert saved is not None
    assert await db_session.scalar(
        select(ToolAuditLog).where(ToolAuditLog.tool_call_id == "failed-call")
    ) is None
