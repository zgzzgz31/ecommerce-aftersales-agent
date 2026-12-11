"""工单创建工具"""
from datetime import datetime
import re
from typing import Annotated
from langchain_core.tools import tool, InjectedToolArg
from sqlalchemy.ext.asyncio import AsyncSession
from app.repositories.ticket_repo import TicketRepository

TICKET_NO_PATTERN = re.compile(r"TK\d{11}")


def extract_ticket_no(result: str) -> str:
    """Extract the public ticket number while preserving the tool response contract."""

    match = TICKET_NO_PATTERN.search(result)
    if match is None:
        raise ValueError("create_ticket returned no ticket number")
    return match.group(0)


@tool
async def create_ticket(
    description: str,
    ticket_type: str,
    conversation_id: Annotated[int, InjectedToolArg],
    db: Annotated[AsyncSession, InjectedToolArg]
) -> str:
    """
    创建人工工单

    Args:
        description: 问题描述
        ticket_type: 工单类型（refund/complaint/technical/other）

    Returns:
        工单创建结果
    """
    repo = TicketRepository(db)

    # 生成工单号：TK + 日期 + 流水号
    date_str = datetime.now().strftime("%Y%m%d")
    date_prefix = f"TK{date_str}"

    # 获取当日工单数量
    today_count = await repo.get_today_count(date_prefix)
    seq = today_count + 1

    ticket_no = f"{date_prefix}{seq:03d}"

    # 创建工单
    await repo.create(
        ticket_no=ticket_no,
        conversation_id=conversation_id,
        description=description,
        ticket_type=ticket_type
    )

    return f"工单已创建，工单号：{ticket_no}，预计24小时内处理。"
