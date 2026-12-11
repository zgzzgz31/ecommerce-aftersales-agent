import json
from typing import Annotated
from langchain_core.tools import InjectedToolArg, tool
from sqlalchemy.ext.asyncio import AsyncSession


@tool
async def submit_return_application(order_id: str, reason: str, source_message_id: int,
                                    within_window: bool, unused: bool, packaging_intact: bool,
                                    conversation_id: Annotated[int, InjectedToolArg],
                                    db: Annotated[AsyncSession, InjectedToolArg]) -> str:
    """Persist a return application only after the frontend confirmation."""
    from app.services.return_application_service import save_application
    row=await save_application(db,conversation_id,order_id,reason,source_message_id,
        {'within_window':within_window,'unused':unused,'packaging_intact':packaging_intact})
    return json.dumps({'application_no':row.application_no,'order_id':row.order_id,
                       'return_status':'已提交，待审核'},ensure_ascii=False)
