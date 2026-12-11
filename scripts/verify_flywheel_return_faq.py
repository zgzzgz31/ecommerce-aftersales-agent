"""Replay general FAQ vs real return actions using the human-published chunk."""
import asyncio
import json
from pathlib import Path
from uuid import uuid4
import httpx
from sqlalchemy import select

from app.config import settings
from app.database import AsyncSessionLocal,engine
from app.models.db_models import KnowledgeChunk,ReviewQueue
from scripts.verify_refund_flow import chat


async def main():
    marker=uuid4().hex[:10]
    session=f'flywheel-faq-check-{marker}';visitor=marker
    report={'session':session,'cases':[]}
    async with AsyncSessionLocal() as db:
        chunk=await db.get(KnowledgeChunk,16)
        assert chunk and chunk.vectorize_status=='done'
        original_answer=chunk.answer
    async with httpx.AsyncClient(base_url='http://127.0.0.1:8000',timeout=120) as client:
        async def run(case,thread,owner,query):
            result=await chat(client,thread,owner,message=query)
            row={'case':case,'query':query,**result};report['cases'].append(row)
            Path('reports/ch09/flywheel-return-faq-live.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
            print(json.dumps({'case':case,'answer':result['answer']},ensure_ascii=False),flush=True)
            return result
        def check_faq(result):
            assert not any(e.get('type') in {'order_options','return_form','ticket_preview'} for e in result['events'])
            assert any(e.get('stage')=='knowledge_retrieval' for e in result['events'])
            citations=[item for e in result['events'] if e.get('type')=='citations' for item in e['items']]
            assert any(c['chunk_id']==16 for c in citations)
            assert any(word in result['answer'] for word in ('订单详情','售后服务'))
            citation=next(c['citation'] for c in citations if c['chunk_id']==16)
            assert f'[{citation}]' in result['answer']
            assert '确认提交退货申请' not in result['answer']
            assert 'RT2026' not in result['answer'] and 'ORD002' not in result['answer']
        first=await run('fresh FAQ',session,visitor,'如何申请退货？');check_faq(first)
        typo=await run('contextual typo',session,visitor,'如何申请拖后');check_faq(typo)
        action=await run('actual application',session,visitor,'我想申请退货')
        assert any(e.get('type')=='order_options' for e in action['events'])
        restored=await run('FAQ after pending selection',session,visitor,'如何申请退货');check_faq(restored)
        stale=await client.post('/api/chat/order-selection',json={'session_id':session,'order_id':'ORD002'})
        assert stale.status_code==422
        previous=json.loads(Path('reports/ch09/return-submit-live.json').read_text(encoding='utf-8'))
        assert previous['session'].startswith('return-submit-check-')
        old=await run('FAQ after submitted return',previous['session'],previous['visitor'],'如何申请退货');check_faq(old)
        progress=await run('focus survives FAQ',previous['session'],previous['visitor'],'这笔订单的退货申请进度到哪了？')
        assert previous['submission']['application_no'] in progress['answer']
        headers={'X-Admin-Token':settings.admin_token}
        detail=await client.get('/api/admin/knowledge/16',headers=headers)
        detail.raise_for_status();assert detail.json()['answer']==original_answer
        report['original_knowledge_preserved']=True
    async with AsyncSessionLocal() as db:
        assert (await db.get(KnowledgeChunk,16)).answer==original_answer
        assert (await db.get(ReviewQueue,28)).review_status=='通过'
    report['passed']=True
    Path('reports/ch09/flywheel-return-faq-live.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    await engine.dispose()


if __name__=='__main__':asyncio.run(main())
