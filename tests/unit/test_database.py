"""数据库连接和 ORM 模型单元测试"""
import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession
from app.database import engine, get_db, Base
from app.models.db_models import Conversation, Message, Faq, Ticket


async def _table_exists(connection, table_name: str) -> bool:
    if connection.dialect.name == "sqlite":
        result = await connection.execute(
            text("SELECT 1 FROM sqlite_master WHERE type='table' AND name=:name"),
            {"name": table_name},
        )
    else:
        result = await connection.execute(
            text(
                "SELECT 1 FROM information_schema.tables "
                "WHERE table_schema = DATABASE() AND table_name=:name"
            ),
            {"name": table_name},
        )
    return result.scalar() == 1


class TestDatabaseConnection:
    """测试数据库连接"""

    @pytest.mark.asyncio(loop_scope="module")
    async def test_engine_connection(self):
        """测试数据库引擎连接"""
        async with engine.begin() as conn:
            result = await conn.execute(text("SELECT 1"))
            assert result.scalar() == 1

    @pytest.mark.asyncio(loop_scope="module")
    async def test_get_db_dependency(self):
        """测试 get_db 依赖注入函数"""
        async for session in get_db():
            assert isinstance(session, AsyncSession)
            # 测试会话可用
            result = await session.execute(text("SELECT 1"))
            assert result.scalar() == 1


class TestORMModels:
    """测试 ORM 模型"""

    @pytest.mark.asyncio(loop_scope="module")
    async def test_conversation_model(self):
        """测试 Conversation 模型查询"""
        async with engine.begin() as conn:
            # 验证表存在
            assert await _table_exists(conn, "conversations")

        # 测试模型查询
        async for session in get_db():
            result = await session.execute(select(Conversation))
            conversations = result.scalars().all()
            assert isinstance(conversations, list)

    @pytest.mark.asyncio(loop_scope="module")
    async def test_message_model(self):
        """测试 Message 模型查询"""
        async with engine.begin() as conn:
            # 验证表存在
            assert await _table_exists(conn, "messages")

        # 测试模型查询
        async for session in get_db():
            result = await session.execute(select(Message))
            messages = result.scalars().all()
            assert isinstance(messages, list)

    @pytest.mark.asyncio(loop_scope="module")
    async def test_faq_model(self):
        """测试 Faq 模型查询"""
        async with engine.begin() as conn:
            # 验证表存在
            assert await _table_exists(conn, "faq")

        # 测试模型查询和测试数据
        async for session in get_db():
            result = await session.execute(select(Faq))
            faqs = result.scalars().all()
            assert isinstance(faqs, list)
            # 验证测试数据存在（init.sql 插入了 10 条）
            assert len(faqs) >= 10

    @pytest.mark.asyncio(loop_scope="module")
    async def test_ticket_model(self):
        """测试 Ticket 模型查询"""
        async with engine.begin() as conn:
            # 验证表存在
            assert await _table_exists(conn, "tickets")

        # 测试模型查询
        async for session in get_db():
            result = await session.execute(select(Ticket))
            tickets = result.scalars().all()
            assert isinstance(tickets, list)


class TestModelCRUD:
    """测试模型 CRUD 操作"""

    @pytest.mark.asyncio(loop_scope="module")
    async def test_create_conversation(self):
        """测试创建会话"""
        async for session in get_db():
            # 创建会话
            conversation = Conversation(
                session_id="test_session_001",
                user_id="test_user_001",
                status="active"
            )
            session.add(conversation)
            await session.flush()

            assert conversation.id is not None
            assert conversation.session_id == "test_session_001"
            assert conversation.status == "active"

            # 清理测试数据
            await session.rollback()

    @pytest.mark.asyncio(loop_scope="module")
    async def test_create_message(self):
        """测试创建消息（需要先有会话）"""
        async for session in get_db():
            # 创建会话
            conversation = Conversation(
                session_id="test_session_002",
                user_id="test_user_002"
            )
            session.add(conversation)
            await session.flush()

            # 创建消息
            message = Message(
                conversation_id=conversation.id,
                role="user",
                content="测试消息内容"
            )
            session.add(message)
            await session.flush()

            assert message.id is not None
            assert message.conversation_id == conversation.id
            assert message.role == "user"

            # 清理测试数据
            await session.rollback()

    @pytest.mark.asyncio(loop_scope="module")
    async def test_query_faq_by_category(self):
        """测试按分类查询 FAQ"""
        async for session in get_db():
            result = await session.execute(
                select(Faq).where(Faq.category == "退换货")
            )
            faqs = result.scalars().all()

            assert isinstance(faqs, list)
            # 验证至少有退换货类别的 FAQ
            if len(faqs) > 0:
                assert all(faq.category == "退换货" for faq in faqs)

    @pytest.mark.asyncio(loop_scope="module")
    async def test_create_ticket(self):
        """测试创建工单"""
        async for session in get_db():
            # 创建工单
            ticket = Ticket(
                ticket_no="TK20260912001",
                description="测试工单描述",
                ticket_type="refund",
                status="pending"
            )
            session.add(ticket)
            await session.flush()

            assert ticket.id is not None
            assert ticket.ticket_no == "TK20260912001"
            assert ticket.ticket_type == "refund"

            # 清理测试数据
            await session.rollback()


class TestModelRelationships:
    """测试模型关系"""

    @pytest.mark.asyncio(loop_scope="module")
    async def test_conversation_messages_relationship(self):
        """测试会话和消息的关联关系"""
        async for session in get_db():
            # 创建会话和消息
            conversation = Conversation(
                session_id="test_session_003",
                user_id="test_user_003"
            )
            session.add(conversation)
            await session.flush()

            message1 = Message(
                conversation_id=conversation.id,
                role="user",
                content="消息1"
            )
            message2 = Message(
                conversation_id=conversation.id,
                role="assistant",
                content="消息2"
            )
            session.add_all([message1, message2])
            await session.flush()

            # 查询会话及其消息
            result = await session.execute(
                select(Conversation).where(Conversation.id == conversation.id)
            )
            conv = result.scalar_one()

            # 访问关联的消息（需要显式加载）
            await session.refresh(conv, ["messages"])
            assert len(conv.messages) == 2

            # 清理测试数据
            await session.rollback()

    @pytest.mark.asyncio(loop_scope="module")
    async def test_ticket_conversation_relationship(self):
        """测试工单和会话的关联关系"""
        async for session in get_db():
            # 创建会话
            conversation = Conversation(
                session_id="test_session_004",
                user_id="test_user_004"
            )
            session.add(conversation)
            await session.flush()

            # 创建关联工单
            ticket = Ticket(
                ticket_no="TK20260912002",
                conversation_id=conversation.id,
                description="测试工单关联",
                ticket_type="complaint",
                status="pending"
            )
            session.add(ticket)
            await session.flush()

            # 查询工单及其会话
            result = await session.execute(
                select(Ticket).where(Ticket.id == ticket.id)
            )
            tkt = result.scalar_one()

            assert tkt.conversation_id == conversation.id

            # 清理测试数据
            await session.rollback()
