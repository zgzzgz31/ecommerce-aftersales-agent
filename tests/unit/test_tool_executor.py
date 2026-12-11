"""ToolExecutor 服务单元测试"""
import asyncio
import pytest
import pytest_asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from langchain_core.messages import ToolMessage

from app.models.db_models import Base, Message, Conversation
from app.config import settings
from app.services.tool_executor import ToolExecutor
from app.tools.registry import ToolRegistry
from app.tools.setup import setup_tools


# 测试数据库配置
TEST_DATABASE_URL = "sqlite+aiosqlite:///:memory:"


@pytest_asyncio.fixture
async def db_engine():
    """创建测试数据库引擎"""
    engine = create_async_engine(
        TEST_DATABASE_URL,
        echo=False,
        future=True
    )

    # 创建所有表
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    yield engine

    # 清理
    await engine.dispose()


@pytest_asyncio.fixture
async def db_session(db_engine):
    """创建测试数据库会话"""
    async_session = async_sessionmaker(
        db_engine,
        class_=AsyncSession,
        expire_on_commit=False
    )

    async with async_session() as session:
        yield session
        await session.rollback()


@pytest_asyncio.fixture
async def test_conversation(db_session):
    """创建测试会话"""
    conversation = Conversation(
        session_id="test-session-123",
        user_id="test-user",
        status="active"
    )
    db_session.add(conversation)
    await db_session.commit()
    await db_session.refresh(conversation)
    return conversation


@pytest_asyncio.fixture
async def tool_registry():
    """创建并初始化工具注册中心"""
    registry = ToolRegistry()

    # 注册所有工具
    setup_tools()

    # 注册测试用的模拟工具
    from app.tools.registry import tool_registry as global_registry

    # 返回全局注册中心（已经包含所有工具）
    yield global_registry

    # 清理
    global_registry.clear()


@pytest_asyncio.fixture
async def tool_executor(db_session, tool_registry):
    """创建 ToolExecutor 实例"""
    return ToolExecutor(db=db_session, tool_registry=tool_registry)


class TestToolExecutorSuccess:
    """测试工具执行成功场景"""

    @pytest.mark.asyncio
    async def test_execute_simple_tool_success(self, tool_executor, test_conversation, db_session):
        """测试执行简单查询工具成功"""
        tool_call = {
            "name": "query_order",
            "args": {"order_id": "ORD123456"},
            "id": "call_test_001"
        }

        result = await tool_executor.execute_tool_call(
            tool_call=tool_call,
            conversation_id=test_conversation.id
        )

        # 验证返回 ToolMessage
        assert isinstance(result, ToolMessage)
        assert result.tool_call_id == "call_test_001"
        assert isinstance(result.content, str)
        assert len(result.content) > 0

        # 验证数据库记录
        from sqlalchemy import select
        stmt = select(Message).where(
            Message.conversation_id == test_conversation.id,
            Message.role == "tool"
        )
        db_result = await db_session.execute(stmt)
        messages = list(db_result.scalars().all())

        assert len(messages) == 1
        message = messages[0]
        assert message.tool_call_id == "call_test_001"
        assert message.tool_name == "query_order"
        assert message.tool_args == {"order_id": "ORD123456"}
        assert message.content == result.content

    @pytest.mark.asyncio
    async def test_execute_product_query_tool(self, tool_executor, test_conversation, db_session):
        """测试执行商品查询工具"""
        tool_call = {
            "name": "query_product",
            "args": {"product_id": "PROD789"},
            "id": "call_test_002"
        }

        result = await tool_executor.execute_tool_call(
            tool_call=tool_call,
            conversation_id=test_conversation.id
        )

        assert isinstance(result, ToolMessage)
        assert result.tool_call_id == "call_test_002"
        assert "商品ID" in result.content or "PROD789" in result.content

    @pytest.mark.asyncio
    async def test_execute_logistics_query_tool(self, tool_executor, test_conversation, db_session):
        """测试执行物流查询工具"""
        tool_call = {
            "name": "query_logistics",
            "args": {"tracking_number": "SF1234567890"},
            "id": "call_test_003"
        }

        result = await tool_executor.execute_tool_call(
            tool_call=tool_call,
            conversation_id=test_conversation.id
        )

        assert isinstance(result, ToolMessage)
        assert result.tool_call_id == "call_test_003"
        assert isinstance(result.content, str)


class TestToolExecutorWithDB:
    """测试需要数据库注入的工具"""

    @pytest.mark.asyncio
    async def test_execute_query_faq_auto_inject_db(
        self, tool_executor, test_conversation, db_session, monkeypatch
    ):
        """测试 query_faq 自动注入 db 参数"""
        from app.knowledge.runtime_client import KnowledgeRuntimeClient
        from app.knowledge.query_understanding import QueryUnderstandingService
        from app.knowledge.schemas import QueryUnderstanding
        from app.models.db_models import KnowledgeChunk
        from knowledge_runtime.schemas import SearchHit

        chunk = KnowledgeChunk(
            category="test",
            questions="测试问题",
            answer="测试答案",
            vectorize_status="done",
        )
        db_session.add(chunk)
        await db_session.commit()

        async def runtime_search(_client, _request):
            return [SearchHit(id=chunk.id, score=0.95)]

        async def understand(_self, raw_query, allowed):
            return QueryUnderstanding(canonical_query=raw_query)

        monkeypatch.setattr(KnowledgeRuntimeClient, "search", runtime_search)
        monkeypatch.setattr(QueryUnderstandingService, "understand", understand)

        tool_call = {
            "name": "query_faq",
            "args": {"keywords": "测试"},
            "id": "call_test_004"
        }

        result = await tool_executor.execute_tool_call(
            tool_call=tool_call,
            conversation_id=test_conversation.id
        )

        assert isinstance(result, ToolMessage)
        assert result.tool_call_id == "call_test_004"
        assert "测试问题" in result.content

    @pytest.mark.asyncio
    async def test_execute_create_ticket_auto_inject_db(self, tool_executor, test_conversation, db_session):
        """测试 create_ticket 自动注入 db 参数"""
        tool_call = {
            "name": "create_ticket",
            "args": {
                "description": "测试工单描述",
                "ticket_type": "other",
            },
            "id": "call_test_005"
        }

        tool_executor.register_pending_confirmation(test_conversation.id, "call_test_005")
        result = await tool_executor.execute_tool_call(
            tool_call=tool_call,
            conversation_id=test_conversation.id,
            confirmation={"decision": "confirm", "tool_call_id": "call_test_005"},
        )

        assert isinstance(result, ToolMessage)
        assert result.tool_call_id == "call_test_005"
        assert "工单已创建" in result.content
        assert "TK" in result.content

        # 验证工单是否真的创建到数据库
        from sqlalchemy import select
        from app.models.db_models import Ticket
        stmt = select(Ticket).where(Ticket.conversation_id == test_conversation.id)
        db_result = await db_session.execute(stmt)
        tickets = list(db_result.scalars().all())

        assert len(tickets) == 1
        assert tickets[0].description == "测试工单描述"
        assert tickets[0].ticket_type == "other"


class TestToolExecutorErrors:
    """测试工具执行错误场景"""

    @pytest.mark.asyncio
    async def test_execute_nonexistent_tool(self, tool_executor, test_conversation, db_session):
        """测试执行不存在的工具"""
        tool_call = {
            "name": "nonexistent_tool",
            "args": {"param": "value"},
            "id": "call_test_006"
        }

        result = await tool_executor.execute_tool_call(
            tool_call=tool_call,
            conversation_id=test_conversation.id
        )

        # 应返回错误 ToolMessage
        assert isinstance(result, ToolMessage)
        assert result.tool_call_id == "call_test_006"
        assert "不存在" in result.content
        assert "nonexistent_tool" in result.content

        # 验证错误也记录到数据库
        from sqlalchemy import select
        stmt = select(Message).where(
            Message.conversation_id == test_conversation.id,
            Message.role == "tool"
        )
        db_result = await db_session.execute(stmt)
        messages = list(db_result.scalars().all())

        assert len(messages) == 1
        assert messages[0].tool_name == "nonexistent_tool"
        assert "不存在" in messages[0].content

    @pytest.mark.asyncio
    async def test_execute_tool_with_invalid_args(self, tool_executor, test_conversation, db_session):
        """测试工具参数错误"""
        # query_order 需要 order_id 参数，这里不提供
        tool_call = {
            "name": "query_order",
            "args": {},  # 缺少必需参数
            "id": "call_test_007"
        }

        result = await tool_executor.execute_tool_call(
            tool_call=tool_call,
            conversation_id=test_conversation.id
        )

        # 应该返回错误信息的 ToolMessage
        assert isinstance(result, ToolMessage)
        assert result.tool_call_id == "call_test_007"
        # 内容应该包含错误信息
        assert "失败" in result.content or "错误" in result.content or "缺少" in result.content


class TestToolExecutorRetry:
    """测试工具执行重试逻辑"""

    @pytest.mark.asyncio
    async def test_tool_timeout_with_retry(self, db_session, test_conversation):
        """测试工具超时重试"""
        # 创建模拟工具注册中心
        registry = ToolRegistry()

        # 创建会超时的模拟工具
        mock_tool = MagicMock()
        mock_tool.name = "timeout_tool"

        # 第一次调用超时，第二次成功
        call_count = 0
        async def mock_ainvoke(args):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                # 第一次超时
                await asyncio.sleep(10)
                return "不应该到这里"
            else:
                # 第二次成功
                return "重试成功"

        mock_tool.ainvoke = mock_ainvoke
        registry.register(mock_tool)

        executor = ToolExecutor(db=db_session, tool_registry=registry)

        tool_call = {
            "name": "timeout_tool",
            "args": {},
            "id": "call_test_008"
        }

        result = await executor.execute_tool_call(
            tool_call=tool_call,
            conversation_id=test_conversation.id
        )

        # 应该在重试后成功
        assert isinstance(result, ToolMessage)
        assert result.tool_call_id == "call_test_008"
        assert "重试成功" in result.content
        assert call_count == 2  # 验证确实重试了

    @pytest.mark.asyncio
    async def test_query_faq_uses_runtime_timeout_while_other_tools_keep_default(
        self, db_session, monkeypatch
    ):
        """Using the short default for dense inference would reject a valid FAQ lookup."""
        executor = ToolExecutor(db=db_session, tool_registry=ToolRegistry())
        executor.MAX_RETRIES = 0
        executor.TIMEOUT_SECONDS = 0.001
        monkeypatch.setattr(settings, "knowledge_runtime_timeout_seconds", 0.05)

        async def slow_lookup(_args):
            await asyncio.sleep(0.01)
            return "dense result"

        faq_tool = MagicMock(name="faq_tool")
        faq_tool.name = "query_faq"
        faq_tool.ainvoke = slow_lookup
        assert await executor._execute_with_retry(faq_tool, {}, 1) == "dense result"

        ordinary_tool = MagicMock(name="ordinary_tool")
        ordinary_tool.name = "query_order"
        ordinary_tool.ainvoke = slow_lookup
        with pytest.raises(Exception, match=r"0\.001"):
            await executor._execute_with_retry(ordinary_tool, {}, 1)

    @pytest.mark.asyncio
    async def test_tool_timeout_exhausted_retries(self, db_session, test_conversation):
        """测试工具超时耗尽重试次数"""
        registry = ToolRegistry()

        # 创建始终超时的模拟工具
        mock_tool = MagicMock()
        mock_tool.name = "always_timeout_tool"

        async def mock_ainvoke(args):
            # 始终超时
            await asyncio.sleep(10)
            return "不应该到这里"

        mock_tool.ainvoke = mock_ainvoke
        registry.register(mock_tool)

        executor = ToolExecutor(db=db_session, tool_registry=registry)

        tool_call = {
            "name": "always_timeout_tool",
            "args": {},
            "id": "call_test_009"
        }

        result = await executor.execute_tool_call(
            tool_call=tool_call,
            conversation_id=test_conversation.id
        )

        # 应返回超时错误
        assert isinstance(result, ToolMessage)
        assert result.tool_call_id == "call_test_009"
        assert "超时" in result.content

    @pytest.mark.asyncio
    async def test_nontransient_tool_exception_is_not_retried(self, db_session, test_conversation):
        """Non-transient failures should not trigger a duplicate call."""
        registry = ToolRegistry()

        mock_tool = MagicMock()
        mock_tool.name = "exception_tool"

        call_count = 0
        async def mock_ainvoke(args):
            nonlocal call_count
            call_count += 1
            raise ValueError("模拟错误")

        mock_tool.ainvoke = mock_ainvoke
        registry.register(mock_tool)

        executor = ToolExecutor(db=db_session, tool_registry=registry)

        tool_call = {
            "name": "exception_tool",
            "args": {},
            "id": "call_test_010"
        }

        result = await executor.execute_tool_call(
            tool_call=tool_call,
            conversation_id=test_conversation.id
        )

        # Non-transient ValueError is returned as a tool failure after one call.
        assert isinstance(result, ToolMessage)
        assert "失败" in result.content
        assert call_count == 1


class TestToolExecutorMultipleTools:
    """测试多个工具顺序执行"""

    @pytest.mark.asyncio
    async def test_execute_multiple_tools_sequentially(self, tool_executor, test_conversation, db_session):
        """Test sequential execution and unknown-tool handling."""
        tool_calls = [
            {
                "name": "query_order",
                "args": {"order_id": "ORD001"},
                "id": "call_001"
            },
            {
                "name": "query_product",
                "args": {"product_id": "PROD001"},
                "id": "call_002"
            },
            {
                "name": "query_logistics",
                "args": {"tracking_number": "SF001"},
                "id": "call_003"
            }
        ]

        results = []
        for tool_call in tool_calls:
            result = await tool_executor.execute_tool_call(
                tool_call=tool_call,
                conversation_id=test_conversation.id
            )
            results.append(result)

        # Logistics is not a builtin unless supplied by an MCP server.
        assert len(results) == 3
        for i, result in enumerate(results):
            assert isinstance(result, ToolMessage)
            assert result.tool_call_id == tool_calls[i]["id"]

        # 验证数据库记录
        from sqlalchemy import select
        stmt = select(Message).where(
            Message.conversation_id == test_conversation.id,
            Message.role == "tool"
        ).order_by(Message.created_at.asc())
        db_result = await db_session.execute(stmt)
        messages = list(db_result.scalars().all())

        assert len(messages) == 3
        assert messages[0].tool_call_id == "call_001"
        assert messages[1].tool_call_id == "call_002"
        assert messages[2].tool_call_id == "call_003"
        assert "不存在" in messages[2].content


class TestToolExecutorEdgeCases:
    """测试边界情况"""

    @pytest.mark.asyncio
    async def test_execute_tool_with_empty_args(self, tool_executor, test_conversation):
        """测试空参数"""
        tool_call = {
            "name": "query_order",
            "args": {},
            "id": "call_empty_args"
        }

        result = await tool_executor.execute_tool_call(
            tool_call=tool_call,
            conversation_id=test_conversation.id
        )

        assert isinstance(result, ToolMessage)
        assert result.tool_call_id == "call_empty_args"

    @pytest.mark.asyncio
    async def test_execute_tool_with_missing_id(self, tool_executor, test_conversation):
        """测试缺少 tool_call_id"""
        tool_call = {
            "name": "query_order",
            "args": {"order_id": "ORD999"}
            # 缺少 id 字段
        }

        result = await tool_executor.execute_tool_call(
            tool_call=tool_call,
            conversation_id=test_conversation.id
        )

        assert isinstance(result, ToolMessage)
        # tool_call_id 应该是空字符串
        assert result.tool_call_id == ""

    @pytest.mark.asyncio
    async def test_db_recording_failure_does_not_break_execution(self, db_session, test_conversation):
        """测试数据库记录失败不影响工具执行"""
        registry = ToolRegistry()

        mock_tool = MagicMock()
        mock_tool.name = "test_tool"
        mock_tool.ainvoke = AsyncMock(return_value="工具执行成功")
        registry.register(mock_tool)

        executor = ToolExecutor(db=db_session, tool_registry=registry)

        # 模拟数据库记录失败
        with patch.object(executor.message_repo, 'add_message', side_effect=Exception("数据库错误")):
            tool_call = {
                "name": "test_tool",
                "args": {},
                "id": "call_db_error"
            }

            result = await executor.execute_tool_call(
                tool_call=tool_call,
                conversation_id=test_conversation.id
            )

            # 工具执行应该成功，即使数据库记录失败
            assert isinstance(result, ToolMessage)
            assert result.content == "工具执行成功"
