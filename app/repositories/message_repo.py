"""消息数据访问层"""
from typing import Optional
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from app.models.db_models import Message


class MessageRepository:
    """消息 Repository

    负责 Message 表的数据访问操作
    """

    def __init__(self, session: AsyncSession):
        """初始化 Repository

        Args:
            session: SQLAlchemy 异步会话对象
        """
        self.session = session

    async def add_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        tool_call_id: Optional[str] = None,
        tool_name: Optional[str] = None,
        tool_args: Optional[dict] = None,
        source_user_message_id: Optional[int] = None,
        retrieved_chunks: Optional[list[dict]] = None,
    ) -> Message:
        """添加消息

        创建并保存新消息到数据库

        Args:
            conversation_id: 所属会话 ID
            role: 消息角色 (user/assistant/tool)
            content: 消息内容
            tool_call_id: 工具调用 ID (仅 tool 角色需要)
            tool_name: 工具名称 (仅 tool 角色需要)
            tool_args: 工具参数 (仅 tool 角色需要)

        Returns:
            Message: 创建的消息对象
        """
        message = Message(
            conversation_id=conversation_id,
            role=role,
            content=content,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            tool_args=tool_args,
            source_user_message_id=source_user_message_id,
            retrieved_chunks=retrieved_chunks,
        )
        self.session.add(message)
        await self.session.flush()  # 刷新以获取生成的 ID
        return message

    async def get_messages_by_conversation(
        self,
        conversation_id: int,
        limit: int = 50
    ) -> list[Message]:
        """查询会话的消息列表

        按创建时间正序返回消息（旧消息在前，新消息在后）

        Args:
            conversation_id: 会话 ID
            limit: 返回消息数量限制，默认 50 条

        Returns:
            list[Message]: 消息对象列表
        """
        stmt = (
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.id.asc())
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())

    async def get_all_messages_by_conversation(self, conversation_id: int) -> list[Message]:
        result = await self.session.execute(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.id.asc())
        )
        return list(result.scalars().all())

    async def get_latest_user_message(self, conversation_id: int) -> Message | None:
        result = await self.session.execute(
            select(Message)
            .where(Message.conversation_id == conversation_id, Message.role == "user")
            .order_by(Message.id.desc())
            .limit(1)
        )
        return result.scalar_one_or_none()
