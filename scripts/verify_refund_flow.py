"""Replay the missing-order return scenario; assert no ticket is created."""
import asyncio
import json
from pathlib import Path
from uuid import uuid4

import httpx
from sqlalchemy import select,func

from app.database import AsyncSessionLocal,engine
from app.models.db_models import Conversation,Ticket,ToolAuditLog


async def chat(client,session,visitor,**payload):
    events=[]
    async with client.stream('POST','/api/chat/stream',json={
        'session_id':session,'visitor_id':visitor,**payload}) as response:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if line.startswith('data:'):events.append(json.loads(line[5:]))
    assert not [event for event in events if event.get('type')=='error'],events
    assert any(event.get('type')=='done' for event in events),events
    return {'answer':''.join(e.get('content','') for e in events if e.get('type')=='chunk'),
            'events':[e for e in events if e.get('type')!='chunk']}


async def main():
    run_id=uuid4().hex[:10]
    session=f'refund-fix-{run_id}'
    report={'session':session,'steps':[]}
    async with httpx.AsyncClient(base_url='http://127.0.0.1:8000',timeout=150) as client:
        first=await chat(client,session,run_id,message='我没有订单号，我想申请退货')
        report['steps'].append({'input':'我没有订单号，我想申请退货',**first})
        options=next(e['items'] for e in first['events'] if e.get('type')=='order_options')
        assert any(order['order_id']=='ORD002' for order in options)
        chosen=await client.post('/api/chat/order-selection',json={'session_id':session,'order_id':'ORD002'})
        chosen.raise_for_status()
        resumed=await chat(client,session,run_id,order_id='ORD002')
        report['steps'].append({'input':'选择 ORD002',**resumed})
        assert any(e.get('stage')=='confidence_gate' and e.get('status')=='accepted' for e in resumed['events'])
        for question in ('没有问题是七天内，并且商品没有使用，包装完好','签收日期是满足的你直接帮我退货'):
            result=await chat(client,session,run_id,message=question)
            report['steps'].append({'input':question,**result})
            assert not any(e.get('type')=='ticket_preview' for e in result['events'])
            assert not any(e.get('type')=='tool_call' and e.get('tool')=='create_ticket' for e in result['events'])
            assert not any(e.get('type')=='order_options' for e in result['events'])
            assert '请提供具体' not in result['answer']
        assert any(word in report['steps'][-1]['answer'] for word in ('申请卡','下方','确认提交'))
        empty_session=f'{session}-empty'
        empty=await chat(client,empty_session,run_id,message='我没有订单，订单列表是空的，想申请退货')
        report['empty_orders']=empty
        assert not any(e.get('type')=='order_options' for e in empty['events'])
        assert any(e.get('type')=='action_options' and any(o['id']=='handoff' for o in e.get('items',[])) for e in empty['events'])
        report['policy_only']=await chat(client,f'{session}-policy',run_id,message='退换货政策是什么？')
        assert not any(e.get('type')=='order_options' for e in report['policy_only']['events'])
    async with AsyncSessionLocal() as db:
        conv=await db.scalar(select(Conversation).where(Conversation.session_id==session))
        report['ticket_count']=await db.scalar(select(func.count()).select_from(Ticket).where(Ticket.conversation_id==conv.id))
        report['ticket_audit_count']=await db.scalar(select(func.count()).select_from(ToolAuditLog).where(
            ToolAuditLog.conversation_id==conv.id,ToolAuditLog.tool_name=='create_ticket'))
        assert report['ticket_count']==report['ticket_audit_count']==0
    report['passed']=True
    Path('reports/ch09/refund-flow-live.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'passed':True,'session':session,'steps':[{k:v for k,v in step.items() if k!='events'} for step in report['steps']],
                      'empty_orders':empty['answer'],'ticket_count':report['ticket_count']},ensure_ascii=False,indent=2))
    await engine.dispose()


if __name__=='__main__':
    asyncio.run(main())
