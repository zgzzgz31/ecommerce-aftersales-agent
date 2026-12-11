"""工单数据访问层"""
from typing import Optional
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession
from app.models.db_models import Ticket


class TicketRepository:
    """工单 Repository

    负责 Ticket 表的数据访问操作
    """

    def __init__(self, session: AsyncSession):
        """初始化 Repository

        Args:
            session: SQLAlchemy 异步会话对象
        """
        self.session = session

    async def create(
        self,
        ticket_no: str,
        conversation_id: int,
        description: str,
        ticket_type: str
    ) -> Ticket:
        """创建工单

        Args:
            ticket_no: 工单号
            conversation_id: 关联会话 ID
            description: 工单描述
            ticket_type: 工单类型 (refund/complaint/technical/other)

        Returns:
            Ticket: 创建的工单对象
        """
        ticket = Ticket(
            ticket_no=ticket_no,
            conversation_id=conversation_id,
            description=description,
            ticket_type=ticket_type,
            status='pending'
        )
        self.session.add(ticket)
        await self.session.flush()  # 刷新以获取生成的 ID
        return ticket

    async def get_by_ticket_no(self, ticket_no: str) -> Optional[Ticket]:
        """根据工单号查询工单

        Args:
            ticket_no: 工单号

        Returns:
            Optional[Ticket]: 工单对象，不存在则返回 None
        """
        stmt = select(Ticket).where(Ticket.ticket_no == ticket_no)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_today_count(self, date_prefix: str) -> int:
        """获取当日工单数量

        根据工单号前缀统计当日已创建的工单数量

        Args:
            date_prefix: 工单号日期前缀，格式如 "20260912"

        Returns:
            int: 当日工单数量
        """
        search_pattern = f"{date_prefix}%"
        stmt = (
            select(func.count(Ticket.id))
            .where(Ticket.ticket_no.like(search_pattern))
        )
        result = await self.session.execute(stmt)
        count = result.scalar()
        return count if count is not None else 0
