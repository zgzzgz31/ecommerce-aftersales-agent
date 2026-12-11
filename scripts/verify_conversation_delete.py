"""Create then delete ONE uniquely marked test conversation via the public API."""
import asyncio
import json
import time
from pathlib import Path
from uuid import uuid4

import aiosqlite
import httpx
from sqlalchemy import select, func

from app.config import settings
from app.database import AsyncSessionLocal, engine
from app.models.db_models import (Conversation, Message, ConversationSummary, Ticket,
    ToolAuditLog, LowConfidenceQuestion, KnowledgeChunk, ReviewQueue)


async def checkpoint_counts(session_id):
    async with aiosqlite.connect(settings.workflow_checkpoint_path) as connection:
        counts = {}
        for table in ('checkpoints','writes'):
            async with connection.execute(f'SELECT COUNT(*) FROM {table} WHERE thread_id=?', (session_id,)) as cursor:
                counts[table] = (await cursor.fetchone())[0]
        return counts


async def main():
    session_id = f'delete-acceptance-{uuid4().hex}'
    visitor_id = session_id
    report = {'session_id': session_id}
    async with AsyncSessionLocal() as db:
        original_knowledge_count = await db.scalar(select(func.count()).select_from(KnowledgeChunk))
    async with httpx.AsyncClient(base_url='http://127.0.0.1:8000',timeout=120) as client:
        for query in ('帮我查订单1001。', '你们快递支持配送到火星吗？'):
            events = []
            async with client.stream('POST','/api/chat/stream',json={
                'session_id':session_id,'visitor_id':visitor_id,'message':query}) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line.startswith('data:'): events.append(json.loads(line[5:]))
            assert not [event for event in events if event.get('type')=='error'], events
        start = time.monotonic()
        while True:
            async with AsyncSessionLocal() as db:
                conversation = await db.scalar(select(Conversation).where(Conversation.session_id==session_id))
                assert conversation and conversation.user_id==visitor_id
                source = await db.scalar(select(LowConfidenceQuestion).where(LowConfidenceQuestion.conversation_id==conversation.id))
                linked_review = source.matched_review_id if source else None
            if linked_review or time.monotonic()-start > 45: break
            await asyncio.sleep(2)
        conversation_id = conversation.id
        report['conversation_id'] = conversation_id
        report['linked_review'] = linked_review
        report['checkpoint_before'] = await checkpoint_counts(session_id)
        assert report['checkpoint_before']['checkpoints'] > 0
        async with AsyncSessionLocal() as db:
            report['before'] = {}
            for model in (Message,ConversationSummary,Ticket,ToolAuditLog,LowConfidenceQuestion):
                report['before'][model.__tablename__] = await db.scalar(select(func.count()).select_from(model).where(model.conversation_id==conversation_id))
            assert report['before']['messages'] >= 4
            assert report['before']['tool_audit_logs'] >= 1
            assert report['before']['low_confidence_questions'] >= 1
        # Scope is the newly created marker only; never select an existing
        # user's conversation as a deletion demonstration.
        assert conversation.session_id.startswith('delete-acceptance-')
        response = await client.delete(f'/api/conversations/{conversation_id}',params={'visitor_id':visitor_id})
        response.raise_for_status()
        report['delete_response'] = response.json()
        assert response.json()['status']=='deleted'
        response = await client.get(f'/api/conversations/{conversation_id}/messages',params={'visitor_id':visitor_id})
        assert response.status_code==404
        response = await client.get('/api/conversations',params={'visitor_id':visitor_id})
        assert response.json()['items']==[]
    async with AsyncSessionLocal() as db:
        assert await db.get(Conversation,conversation_id) is None
        report['after'] = {}
        for model in (Message,ConversationSummary,Ticket,ToolAuditLog,LowConfidenceQuestion):
            count = await db.scalar(select(func.count()).select_from(model).where(model.conversation_id==conversation_id))
            report['after'][model.__tablename__] = count
            assert count==0
        assert await db.scalar(select(func.count()).select_from(KnowledgeChunk))==original_knowledge_count
        report['knowledge_count_unchanged'] = original_knowledge_count
        if linked_review:
            review = await db.get(ReviewQueue,linked_review)
            remaining = await db.scalar(select(func.count()).select_from(LowConfidenceQuestion).where(LowConfidenceQuestion.matched_review_id==linked_review))
            assert (review is None and remaining==0) or review.occurrence_count==remaining
            report['shared_review_remaining_count'] = remaining
    report['checkpoint_after'] = await checkpoint_counts(session_id)
    assert report['checkpoint_after']=={'checkpoints':0,'writes':0}
    report['passed'] = True
    Path('reports/ch09/conversation-delete-live.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    await engine.dispose()


if __name__=='__main__':
    asyncio.run(main())
