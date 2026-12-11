"""Explicit frontend confirmation for the local return-application workflow."""
from typing import Literal
from datetime import datetime
from fastapi import APIRouter,Depends,HTTPException
from pydantic import BaseModel,ConfigDict,Field,StrictBool,field_validator
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.db_models import Conversation,Message
from app.services.conversation_lifecycle import conversation_operation
from app.services.return_application_service import find_application,receipt
from app.services.tool_executor import ToolExecutor
from app.tools.registry import tool_registry
from app.tools.setup import setup_tools

router=APIRouter()


class ReturnSubmission(BaseModel):
    model_config=ConfigDict(extra='forbid')
    session_id:str=Field(min_length=1,max_length=100)
    visitor_id:str=Field(min_length=1,max_length=100)
    source_message_id:int=Field(gt=0)
    order_id:str=Field(min_length=1,max_length=64)
    reason:Literal['质量问题','与描述不符','不想要了','商品损坏','其他']
    within_window:StrictBool
    unused:StrictBool
    packaging_intact:StrictBool
    confirmed:StrictBool

    @field_validator('confirmed')
    @classmethod
    def require_confirmation(cls,value):
        if value is not True:raise ValueError('Explicit confirmation is required')
        return value


@router.post('/chat/return-applications')
async def submit_return(request:ReturnSubmission,db:AsyncSession=Depends(get_db)):
    from app.api.routes import chat_service
    async with conversation_operation(request.session_id,deletion=True):
        conversation=await db.scalar(select(Conversation).where(Conversation.session_id==request.session_id).with_for_update())
        if conversation is None:raise HTTPException(404,'Conversation not found')
        if conversation.user_id!=request.visitor_id.strip():raise HTTPException(403,'该会话不属于当前用户')
        if not all((request.within_window,request.unused,request.packaging_intact)):
            raise HTTPException(422,'请核实七天内、未使用和包装完好的条件；不满足或有质量争议时请联系人工')
        existing=await find_application(db,conversation.user_id,request.order_id)
        if existing:
            if existing.receipt_message_id is None:
                recovery=Message(conversation_id=existing.conversation_id,role='assistant',content=receipt(existing))
                db.add(recovery);await db.flush();existing.receipt_message_id=recovery.id
                await db.commit()
            return {'status':existing.status,'application_no':existing.application_no,
                    'order_id':existing.order_id,'message':receipt(existing),
                    'assistant_message_id':existing.receipt_message_id,'duplicate':True}
        source=await db.get(Message,request.source_message_id)
        latest=await db.scalar(select(Message.id).where(Message.conversation_id==conversation.id,
            Message.role=='assistant').order_by(Message.id.desc()).limit(1))
        if not source or source.conversation_id!=conversation.id or source.role!='assistant' or source.id!=latest:
            raise HTTPException(409,'申请卡片已失效，请使用本会话最新回复中的申请卡')
        context=await chat_service.return_application_context(request.session_id)
        if context.get('selected_order_id')!=request.order_id:
            raise HTTPException(409,'所选订单已经改变，请重新核对')
        if context.get('route')!='refund' or not (context.get('confidence_features') or {}).get('confident'):
            raise HTTPException(409,'当前尚未完成退货政策核对，请先确认退货条件')
        if tool_registry.get_spec('submit_return_application') is None:setup_tools()
        executor=ToolExecutor(db,tool_registry)
        call_id=f'return-confirm-{source.id}'
        executor.register_pending_confirmation(conversation.id,call_id)
        args=request.model_dump(include={'order_id','reason','source_message_id','within_window','unused','packaging_intact'})
        result=await executor.execute_tool_call({'id':call_id,'name':'submit_return_application','args':args},
            conversation.id,confirmation={'decision':'confirm','tool_call_id':call_id,'source':'return_form'})
        if (result.additional_kwargs or {}).get('tool_execution',{}).get('status')!='成功':
            await db.commit()
            raise HTTPException(422,'退货申请未提交，请检查订单状态与条件；需要时联系人工')
        application=await find_application(db,conversation.user_id,request.order_id)
        if application is None:raise HTTPException(503,'未能确认申请记录，请稍后重试')
        message=Message(conversation_id=conversation.id,role='assistant',content=receipt(application),
            source_user_message_id=source.source_user_message_id)
        db.add(message);await db.flush()
        application.receipt_message_id=message.id
        conversation.updated_at=datetime.utcnow()
        await db.commit()
        return {'status':application.status,'application_no':application.application_no,
                'order_id':application.order_id,'message':message.content,
                'assistant_message_id':message.id,'duplicate':False}
