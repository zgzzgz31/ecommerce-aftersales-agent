"""Persistence helpers for best-effort tool execution auditing."""

import logging
from typing import Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import ToolAuditLog

logger = logging.getLogger(__name__)


class ToolAuditRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def record(
        self,
        *,
        conversation_id: Optional[int],
        tool_call_id: str,
        tool_name: str,
        tool_source: str,
        mcp_server: Optional[str],
        arguments: Optional[dict],
        result_summary: Optional[str],
        status: str,
        error_message: Optional[str],
        retry_count: int,
        duration_ms: int,
    ) -> Optional[ToolAuditLog]:
        row = ToolAuditLog(
            conversation_id=conversation_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            tool_source=tool_source,
            mcp_server=mcp_server,
            arguments=arguments,
            result_summary=result_summary,
            status=status,
            error_message=error_message,
            retry_count=retry_count,
            duration_ms=duration_ms,
        )
        try:
            async with self.session.begin_nested():
                self.session.add(row)
                await self.session.flush()
            return row
        except Exception:
            logger.exception("Failed to persist tool audit log for %s", tool_call_id)
            return None
