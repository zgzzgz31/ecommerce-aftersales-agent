"""Normal chat -> chosen order -> confirmed local application -> stable progress."""
import asyncio
import json
from pathlib import Path
from uuid import uuid4
import httpx
from sqlalchemy import select,func

from app.database import AsyncSessionLocal,engine
from app.models.db_models import Conversation,ReturnApplication,Ticket,ToolAuditLog
from scripts.verify_refund_flow import chat


async def main():
    marker=uuid4().hex[:10]
    session=f'return-submit-check-{marker}'
    visitor=f'return-submit-owner-{marker}'
    report={'session':session,'visitor':visitor,'steps':[]}
    async with httpx.AsyncClient(base_url='http://127.0.0.1:8000',timeout=150) as client:
        for payload in ({'message':'我想申请退货'},{'order_id':'ORD002'},
            {'message':'七天内，商品没有使用，包装完好，帮我申请退货'}):
            if 'order_id' in payload:
                response=await client.post('/api/chat/order-selection',json={'session_id':session,'order_id':'ORD002'})
                response.raise_for_status()
            step=await chat(client,session,visitor,**payload)
            report['steps'].append(step)
        final=report['steps'][-1]
        form=next(e for e in final['events'] if e.get('type')=='return_form')
        source=next(e['assistant_message_id'] for e in final['events'] if e.get('type')=='done')
        payload={'session_id':session,'visitor_id':visitor,'source_message_id':source,
            'order_id':form['order_id'],'reason':'不想要了','within_window':True,'unused':True,
            'packaging_intact':True,'confirmed':True}
        async with AsyncSessionLocal() as db:
            assert await db.scalar(select(func.count()).select_from(ReturnApplication).where(ReturnApplication.visitor_id==visitor))==0
        assert (await client.post('/api/chat/return-applications',json={**payload,'confirmed':False})).status_code==422
        assert (await client.post('/api/chat/return-applications',json={**payload,'visitor_id':'wrong-owner'})).status_code==403
        saved=await client.post('/api/chat/return-applications',json=payload)
        saved.raise_for_status();report['submission']=saved.json()
        replay=await client.post('/api/chat/return-applications',json=payload)
        replay.raise_for_status();report['duplicate']=replay.json()
        assert saved.json()['application_no']==replay.json()['application_no']
        assert saved.json()['status']=='submitted' and replay.json()['duplicate']
        progress=await chat(client,session,visitor,message='这笔订单的退货申请进度到哪了？')
        report['progress']=progress
        assert saved.json()['application_no'] in progress['answer']
        assert any(word in progress['answer'] for word in ('待审核','等待审核','审核中'))
        assert '退款已到账' not in progress['answer']
        history=await client.get('/api/conversations',params={'visitor_id':visitor})
        conv_id=history.json()['items'][0]['conversation_id']
        history=await client.get(f'/api/conversations/{conv_id}/messages',params={'visitor_id':visitor})
        assert any(saved.json()['application_no'] in m['content'] for m in history.json()['messages'])
    async with AsyncSessionLocal() as db:
        conv=await db.scalar(select(Conversation).where(Conversation.session_id==session))
        report['application_rows']=await db.scalar(select(func.count()).select_from(ReturnApplication).where(ReturnApplication.visitor_id==visitor))
        report['ticket_rows']=await db.scalar(select(func.count()).select_from(Ticket).where(Ticket.conversation_id==conv.id))
        audit=await db.scalar(select(ToolAuditLog).where(ToolAuditLog.conversation_id==conv.id,
            ToolAuditLog.tool_name=='submit_return_application'))
        report['audit']={'status':audit.status,'retry_count':audit.retry_count}
        assert report['application_rows']==1 and report['ticket_rows']==0 and audit.status=='成功'
    report['passed']=True
    Path('reports/ch09/return-submit-live.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'passed':True,'session':session,'submission':report['submission'],
        'progress':progress['answer'],'application_rows':report['application_rows'],'audit':report['audit']},ensure_ascii=False,indent=2))
    await engine.dispose()


if __name__=='__main__':asyncio.run(main())
