"""会话数据访问层"""
from typing import Optional
from sqlalchemy import or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession
from app.models.db_models import Conversation


class ConversationRepository:
    """会话 Repository

    负责 Conversation 表的数据访问操作
    """

    def __init__(self, session: AsyncSession):
        """初始化 Repository

        Args:
            session: SQLAlchemy 异步会话对象
        """
        self.session = session

    async def get_or_create(self, session_id: str) -> Conversation:
        """获取或创建会话

        根据 session_id 查询会话，如果不存在则创建新会话

        Args:
            session_id: 会话标识符

        Returns:
            Conversation: 会话对象
        """
        # 尝试查询现有会话
        stmt = select(Conversation).where(Conversation.session_id == session_id)
        result = await self.session.execute(stmt)
        conversation = result.scalar_one_or_none()

        # 如果不存在则创建新会话
        if conversation is None:
            conversation = Conversation(
                session_id=session_id,
                status='active'
            )
            self.session.add(conversation)
            await self.session.flush()  # 刷新以获取生成的 ID

        return conversation

    async def get_by_id(self, conversation_id: int) -> Optional[Conversation]:
        """根据 ID 查询会话

        Args:
            conversation_id: 会话 ID

        Returns:
            Optional[Conversation]: 会话对象，不存在则返回 None
        """
        stmt = select(Conversation).where(Conversation.id == conversation_id)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_for_visitor(self, visitor_id: str) -> list[Conversation]:
        visitor_id = (visitor_id or "").strip()
        if not visitor_id:
            raise ValueError("visitor_id must not be blank")
        result = await self.session.execute(
            select(Conversation)
            .where(Conversation.user_id == visitor_id)
            .order_by(Conversation.updated_at.desc(), Conversation.id.desc())
        )
        return list(result.scalars().all())

    async def bind_visitor(self, conversation_id: int, visitor_id: str) -> Conversation:
        visitor_id = (visitor_id or "").strip()
        if not visitor_id:
            raise ValueError("visitor_id must not be blank")
        await self.session.execute(
            update(Conversation)
            .where(
                Conversation.id == conversation_id,
                or_(Conversation.user_id.is_(None), Conversation.user_id == visitor_id),
            )
            .values(user_id=visitor_id)
        )
        conversation = await self.get_by_id(conversation_id)
        if conversation is None:
            raise ValueError("conversation not found")
        if conversation.user_id != visitor_id:
            raise PermissionError("conversation belongs to another visitor")
        await self.session.flush()
        return conversation

    async def update_context_boundaries(
        self,
        conversation_id: int,
        *,
        summary: str | None,
        summary_upto_msg_id: int | None,
        layer1_from_msg_id: int | None,
    ) -> None:
        conversation = await self.get_by_id(conversation_id)
        if conversation is None:
            raise ValueError("conversation not found")
        conversation.summary = summary
        conversation.summary_upto_msg_id = summary_upto_msg_id
        conversation.layer1_from_msg_id = layer1_from_msg_id
        await self.session.flush()
