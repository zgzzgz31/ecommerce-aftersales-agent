"""Persistent return receipts and owner-scoped overrides of simulated progress."""
import json
from datetime import datetime
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.models.db_models import ReturnApplication, Conversation, Message
from app.workflow.demo_orders import get_demo_order


RETURN_REASONS = ('质量问题','与描述不符','不想要了','商品损坏','其他')


async def find_application(db, visitor_id, order_id):
    return await db.scalar(select(ReturnApplication).where(
        ReturnApplication.visitor_id==visitor_id, ReturnApplication.order_id==order_id))


def receipt(row):
    return (f'退货申请已提交，正在等待审核。\n\n'
            f'- 申请编号：**{row.application_no}**\n'
            f'- 订单：**{row.order_id}** · {row.product}\n'
            f'- 退货原因：{row.reason}\n\n'
            '审核结果和寄回指引请以申请进度为准；当前尚未完成退货或退款。')


async def save_application(db, conversation_id, order_id, reason, source_message_id, conditions):
    conversation=await db.get(Conversation,conversation_id)
    source=await db.get(Message,source_message_id)
    if not conversation or not conversation.user_id or not source or source.conversation_id!=conversation_id or source.role!='assistant':
        raise ValueError('Invalid return source')
    if reason not in RETURN_REASONS or not all(conditions.get(k) is True for k in ('within_window','unused','packaging_intact')):
        raise ValueError('请核实退货条件并选择原因；特殊情况请联系人工协助')
    order=get_demo_order(order_id)
    if order is None or order.get('status')!='已签收':
        raise ValueError('当前订单状态不支持此退货申请，请联系人工核实')
    existing=await find_application(db,conversation.user_id,order_id)
    if existing:
        return existing
    row=ReturnApplication(application_no=f'RT{datetime.now():%Y%m%d}{uuid4().hex[:12].upper()}',
        conversation_id=conversation_id,visitor_id=conversation.user_id,source_message_id=source_message_id,
        order_id=order_id,product=order['product'],amount=str(order['amount']),reason=reason,
        conditions=conditions,status='submitted')
    try:
        async with db.begin_nested():
            db.add(row);await db.flush()
    except IntegrityError:
        row=await find_application(db,conversation.user_id,order_id)
        if row is None:raise
    return row


async def overlay_return_progress(db, conversation_id, tool_name, arguments, original):
    """MCP remains independent; the app uses its authoritative local receipt."""
    if tool_name not in {'query_order','query_return_progress'} or not hasattr(db,'execute'):
        return original
    conversation=await db.get(Conversation,conversation_id)
    if not conversation or not conversation.user_id:return original
    order_id=str(arguments.get('order_id',''))
    application=await find_application(db,conversation.user_id,order_id)
    if tool_name=='query_return_progress':
        return {'order_id':order_id,'return_status':'已提交，待审核' if application else '未提交',
                'application_no':application.application_no if application else None,
                'status_text':'退货申请已记录，等待审核；尚未寄回、验货或退款。' if application else '本账号未找到已提交的退货申请。'}
    if application:
        data=json.loads(original) if isinstance(original,str) else dict(original)
        data.update(return_status='已提交，待审核',application_no=application.application_no)
        return data
    return original
