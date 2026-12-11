"""端到端测试：工具调用完整流程"""
import pytest


pytestmark = pytest.mark.external


@pytest.mark.asyncio
async def test_e2e_query_order():
    """端到端测试：查询订单"""
    from app.services.chat_service import ChatService
    from app.database import get_db
    from app.tools.setup import setup_tools

    setup_tools()

    async for db in get_db():
        chat_service = ChatService()

        events = []
        async for event in chat_service.stream_chat(
            session_id="e2e_order_test",
            message="查询订单ORD001的状态",
            db=db
        ):
            events.append(event)

        # 验证完整流程
        event_types = [e["type"] for e in events]

        # 必须包含工具调用
        assert "tool_call" in event_types, "应该调用工具"
        assert "tool_result" in event_types, "应该返回工具结果"
        assert "chunk" in event_types, "应该流式输出回答"
        assert "done" in event_types, "应该有完成信号"

        # 验证工具调用内容
        tool_call_event = next(e for e in events if e["type"] == "tool_call")
        assert tool_call_event["tool"] in ["query_order", "query_logistics"]

        # 验证数据库记录
        from app.repositories.conversation_repo import ConversationRepository
        from app.repositories.message_repo import MessageRepository

        conv_repo = ConversationRepository(db)
        msg_repo = MessageRepository(db)

        conv = await conv_repo.get_or_create("e2e_order_test")
        messages = await msg_repo.get_messages_by_conversation(conv.id)

        # 应该有3条消息：user + tool + assistant
        assert len(messages) >= 3
        roles = [msg.role for msg in messages]
        assert "user" in roles
        assert "tool" in roles
        assert "assistant" in roles


@pytest.mark.asyncio
async def test_e2e_query_faq():
    """端到端测试：查询FAQ"""
    from app.services.chat_service import ChatService
    from app.database import get_db
    from app.tools.setup import setup_tools

    setup_tools()

    async for db in get_db():
        chat_service = ChatService()

        events = []
        async for event in chat_service.stream_chat(
            session_id="e2e_faq_test",
            message="退货政策是什么",
            db=db
        ):
            events.append(event)

        event_types = [e["type"] for e in events]

        # 应该调用 query_faq 工具
        assert "tool_call" in event_types

        tool_call_event = next(e for e in events if e["type"] == "tool_call")
        assert tool_call_event["tool"] == "query_faq"

        # 工具结果应该包含FAQ内容
        tool_result_event = next(e for e in events if e["type"] == "tool_result")
        assert "退货" in tool_result_event["result"]


@pytest.mark.asyncio
async def test_e2e_shipping_fee_uses_query_faq():
    """端到端测试：邮费咨询通过 query_faq 返回运费指引。"""
    from app.services.chat_service import ChatService
    from app.database import get_db
    from app.tools.setup import setup_tools

    setup_tools()

    async for db in get_db():
        chat_service = ChatService()

        events = []
        async for event in chat_service.stream_chat(
            session_id="e2e_faq_miss",
            message="邮费是多少",
            db=db
        ):
            events.append(event)

        assert "tool_call" in [event["type"] for event in events]
        tool_call_event = next(event for event in events if event["type"] == "tool_call")
        assert tool_call_event["tool"] == "query_faq"

        tool_result_event = next(event for event in events if event["type"] == "tool_result")
        assert "\u8fd0\u8d39" in tool_result_event["result"]
        assert "\u5305\u90ae" in tool_result_event["result"]
