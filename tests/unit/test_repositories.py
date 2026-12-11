"""Repository 层单元测试

测试所有 Repository 类的数据访问操作
"""
import pytest
import pytest_asyncio
from datetime import datetime
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy.pool import StaticPool
from app.database import Base
from app.models.db_models import Conversation, Message, Faq, Ticket
from app.repositories import (
    ConversationRepository,
    MessageRepository,
    FaqRepository,
    TicketRepository,
)


# 测试数据库 URL (SQLite 内存数据库)
TEST_DATABASE_URL = "sqlite+aiosqlite:///:memory:"


@pytest_asyncio.fixture
async def engine():
    """创建测试数据库引擎"""
    engine = create_async_engine(
        TEST_DATABASE_URL,
        echo=False,
        poolclass=StaticPool,
    )

    # 创建所有表
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    yield engine

    # 清理
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()


@pytest_asyncio.fixture
async def session(engine):
    """创建测试会话"""
    async_session = async_sessionmaker(
        engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )

    async with async_session() as session:
        yield session
        await session.rollback()


@pytest_asyncio.fixture
async def sample_conversation(session: AsyncSession):
    """创建示例会话"""
    conversation = Conversation(
        session_id="test-session-001",
        status="active"
    )
    session.add(conversation)
    await session.flush()
    return conversation


@pytest_asyncio.fixture
async def sample_faq(session: AsyncSession):
    """创建示例 FAQ"""
    faq = Faq(
        question="如何申请退款？",
        answer="您可以在订单详情页点击退款按钮申请退款。",
        category="售后",
        keywords="退款,退货,申请"
    )
    session.add(faq)
    await session.flush()
    return faq


# ConversationRepository 测试
class TestConversationRepository:
    """ConversationRepository 测试类"""

    @pytest.mark.asyncio
    async def test_get_or_create_new(self, session: AsyncSession):
        """测试创建新会话"""
        repo = ConversationRepository(session)

        conversation = await repo.get_or_create("new-session-123")

        assert conversation is not None
        assert conversation.id is not None
        assert conversation.session_id == "new-session-123"
        assert conversation.status == "active"

    @pytest.mark.asyncio
    async def test_get_or_create_existing(self, session: AsyncSession, sample_conversation: Conversation):
        """测试获取已存在的会话"""
        repo = ConversationRepository(session)

        conversation = await repo.get_or_create(sample_conversation.session_id)

        assert conversation.id == sample_conversation.id
        assert conversation.session_id == sample_conversation.session_id

    @pytest.mark.asyncio
    async def test_get_by_id_exists(self, session: AsyncSession, sample_conversation: Conversation):
        """测试根据 ID 查询存在的会话"""
        repo = ConversationRepository(session)

        conversation = await repo.get_by_id(sample_conversation.id)

        assert conversation is not None
        assert conversation.id == sample_conversation.id
        assert conversation.session_id == sample_conversation.session_id

    @pytest.mark.asyncio
    async def test_get_by_id_not_exists(self, session: AsyncSession):
        """测试根据 ID 查询不存在的会话"""
        repo = ConversationRepository(session)

        conversation = await repo.get_by_id(99999)

        assert conversation is None


# MessageRepository 测试
class TestMessageRepository:
    """MessageRepository 测试类"""

    @pytest.mark.asyncio
    async def test_add_message_basic(self, session: AsyncSession, sample_conversation: Conversation):
        """测试添加普通消息"""
        repo = MessageRepository(session)

        message = await repo.add_message(
            conversation_id=sample_conversation.id,
            role="user",
            content="你好，我想咨询一下"
        )

        assert message is not None
        assert message.id is not None
        assert message.conversation_id == sample_conversation.id
        assert message.role == "user"
        assert message.content == "你好，我想咨询一下"
        assert message.tool_call_id is None
        assert message.tool_name is None
        assert message.tool_args is None

    @pytest.mark.asyncio
    async def test_add_message_with_tool_info(self, session: AsyncSession, sample_conversation: Conversation):
        """测试添加带工具信息的消息"""
        repo = MessageRepository(session)

        tool_args = {"keywords": "退款"}
        message = await repo.add_message(
            conversation_id=sample_conversation.id,
            role="tool",
            content="搜索结果...",
            tool_call_id="call_123",
            tool_name="search_faq",
            tool_args=tool_args
        )

        assert message.role == "tool"
        assert message.tool_call_id == "call_123"
        assert message.tool_name == "search_faq"
        assert message.tool_args == tool_args

    @pytest.mark.asyncio
    async def test_get_messages_by_conversation(self, session: AsyncSession, sample_conversation: Conversation):
        """测试查询会话消息列表"""
        repo = MessageRepository(session)

        # 添加多条消息
        await repo.add_message(sample_conversation.id, "user", "第一条消息")
        await repo.add_message(sample_conversation.id, "assistant", "第二条消息")
        await repo.add_message(sample_conversation.id, "user", "第三条消息")
        await session.commit()

        messages = await repo.get_messages_by_conversation(sample_conversation.id)

        assert len(messages) == 3
        assert messages[0].content == "第一条消息"
        assert messages[1].content == "第二条消息"
        assert messages[2].content == "第三条消息"

    @pytest.mark.asyncio
    async def test_get_messages_with_limit(self, session: AsyncSession, sample_conversation: Conversation):
        """测试查询消息列表限制数量"""
        repo = MessageRepository(session)

        # 添加 5 条消息
        for i in range(5):
            await repo.add_message(sample_conversation.id, "user", f"消息 {i+1}")
        await session.commit()

        messages = await repo.get_messages_by_conversation(sample_conversation.id, limit=3)

        assert len(messages) == 3

    @pytest.mark.asyncio
    async def test_get_messages_empty(self, session: AsyncSession, sample_conversation: Conversation):
        """测试查询空消息列表"""
        repo = MessageRepository(session)

        messages = await repo.get_messages_by_conversation(sample_conversation.id)

        assert len(messages) == 0


# FaqRepository 测试
class TestFaqRepository:
    """FaqRepository 测试类"""

    @pytest.mark.asyncio
    async def test_search_by_keywords(self, session: AsyncSession):
        """测试通过 keywords 字段搜索"""
        repo = FaqRepository(session)

        # 创建测试数据
        faq1 = Faq(question="问题1", answer="答案1", keywords="退款,退货")
        faq2 = Faq(question="问题2", answer="答案2", keywords="发货,物流")
        faq3 = Faq(question="问题3", answer="答案3", keywords="退款,申请")
        session.add_all([faq1, faq2, faq3])
        await session.commit()

        results = await repo.search("退款")

        assert len(results) == 2
        assert all("退款" in faq.keywords for faq in results)

    @pytest.mark.asyncio
    async def test_search_by_question(self, session: AsyncSession):
        """测试通过 question 字段搜索"""
        repo = FaqRepository(session)

        # 创建测试数据
        faq1 = Faq(question="如何申请退款？", answer="答案1", keywords="售后")
        faq2 = Faq(question="如何查看物流？", answer="答案2", keywords="物流")
        faq3 = Faq(question="退款需要多久？", answer="答案3", keywords="售后")
        session.add_all([faq1, faq2, faq3])
        await session.commit()

        results = await repo.search("退款")

        assert len(results) == 2
        assert all("退款" in faq.question for faq in results)

    @pytest.mark.asyncio
    async def test_search_with_limit(self, session: AsyncSession):
        """测试搜索结果数量限制"""
        repo = FaqRepository(session)

        # 创建 5 条包含 "退款" 的 FAQ
        for i in range(5):
            faq = Faq(question=f"退款问题{i+1}", answer=f"答案{i+1}", keywords="退款")
            session.add(faq)
        await session.commit()

        results = await repo.search("退款", limit=3)

        assert len(results) == 3

    @pytest.mark.asyncio
    async def test_search_no_results(self, session: AsyncSession, sample_faq: Faq):
        """测试搜索无结果"""
        repo = FaqRepository(session)

        results = await repo.search("不存在的关键词xyz123")

        assert len(results) == 0


# TicketRepository 测试
class TestTicketRepository:
    """TicketRepository 测试类"""

    @pytest.mark.asyncio
    async def test_create_ticket(self, session: AsyncSession, sample_conversation: Conversation):
        """测试创建工单"""
        repo = TicketRepository(session)

        ticket = await repo.create(
            ticket_no="20260912001",
            conversation_id=sample_conversation.id,
            description="用户申请退款",
            ticket_type="refund"
        )

        assert ticket is not None
        assert ticket.id is not None
        assert ticket.ticket_no == "20260912001"
        assert ticket.conversation_id == sample_conversation.id
        assert ticket.description == "用户申请退款"
        assert ticket.ticket_type == "refund"
        assert ticket.status == "pending"

    @pytest.mark.asyncio
    async def test_get_by_ticket_no_exists(self, session: AsyncSession, sample_conversation: Conversation):
        """测试根据工单号查询存在的工单"""
        repo = TicketRepository(session)

        # 创建工单
        created_ticket = await repo.create(
            ticket_no="20260912002",
            conversation_id=sample_conversation.id,
            description="测试工单",
            ticket_type="complaint"
        )
        await session.commit()

        ticket = await repo.get_by_ticket_no("20260912002")

        assert ticket is not None
        assert ticket.id == created_ticket.id
        assert ticket.ticket_no == "20260912002"

    @pytest.mark.asyncio
    async def test_get_by_ticket_no_not_exists(self, session: AsyncSession):
        """测试根据工单号查询不存在的工单"""
        repo = TicketRepository(session)

        ticket = await repo.get_by_ticket_no("99999999999")

        assert ticket is None

    @pytest.mark.asyncio
    async def test_get_today_count(self, session: AsyncSession, sample_conversation: Conversation):
        """测试获取当日工单数量"""
        repo = TicketRepository(session)

        # 创建多个工单
        await repo.create("20260912001", sample_conversation.id, "工单1", "refund")
        await repo.create("20260912002", sample_conversation.id, "工单2", "complaint")
        await repo.create("20260912003", sample_conversation.id, "工单3", "technical")
        await repo.create("20260911001", sample_conversation.id, "昨天的工单", "other")
        await session.commit()

        count = await repo.get_today_count("20260912")

        assert count == 3

    @pytest.mark.asyncio
    async def test_get_today_count_zero(self, session: AsyncSession):
        """测试获取当日工单数量为零"""
        repo = TicketRepository(session)

        count = await repo.get_today_count("20260912")

        assert count == 0
