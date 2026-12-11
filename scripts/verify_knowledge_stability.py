"""Replay actual warranty regressions through chat; never approve knowledge."""
import asyncio
import json
import time
from pathlib import Path
from uuid import uuid4

import httpx
from sqlalchemy import select

from app.config import settings
from app.database import AsyncSessionLocal, engine
from app.models.db_models import Conversation, Message, LowConfidenceQuestion


async def main():
    run_id = uuid4().hex[:8]
    report = {'run_id': run_id, 'cases': []}
    cases = [
        ('电子产品保修期多久', 8, '1年'),
        ('电子产品保修期是多久', 8, '1年'),
        ('电子产品保修期是多久？', 8, '1年'),
        ('买的电子产品能保修多长时间？', 8, '1年'),
        ('你们周末客服几点上班几点下班？', 11, None),
        ('邮费是多少', 1, '8'),
        ('退换货政策和流程是什么？请分点说明。', 3, '7天'),
        ('MEW-X200有IP68防水认证吗？', None, None),
    ]
    async with httpx.AsyncClient(base_url='http://127.0.0.1:8000', timeout=120) as client:
        for query, expected_id, fact in cases:
            events = []
            start = time.monotonic()
            first_chunk = None
            async with client.stream('POST', '/api/chat/stream', json={
                'message': query, 'session_id': f'stability-{run_id}',
                'visitor_id': f'stability-{run_id}',
            }) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith('data:'): continue
                    event = json.loads(line[5:])
                    events.append(event)
                    if first_chunk is None and event.get('type') == 'chunk':
                        first_chunk = round(time.monotonic()-start, 2)
            answer = ''.join(e.get('content','') for e in events if e.get('type') == 'chunk')
            async with AsyncSessionLocal() as db:
                conversation = await db.scalar(select(Conversation).where(Conversation.session_id == f'stability-{run_id}'))
                message = await db.scalar(select(Message).where(Message.conversation_id == conversation.id,
                    Message.role == 'assistant').order_by(Message.id.desc()).limit(1))
                evidence = message.retrieved_chunks or []
            refused = '无法可靠回答' in answer or '知识库服务暂时不可用' in answer
            errors = [e for e in events if e.get('type') == 'error']
            passed = not errors and (refused if expected_id is None else
                not refused and expected_id in {e['chunk_id'] for e in evidence} and (not fact or fact in answer.replace(' ','')))
            case = {'query': query, 'expected_chunk': expected_id, 'passed': passed,
                    'answer': answer, 'evidence_ids': [e['chunk_id'] for e in evidence],
                    'first_chunk_seconds': first_chunk, 'elapsed_seconds': round(time.monotonic()-start,2),
                    'errors': errors}
            print(json.dumps(case, ensure_ascii=False), flush=True)
            report['cases'].append(case)
        response = await client.post('/api/admin/reviews/19/recheck', headers={'X-Admin-Token':settings.admin_token})
        response.raise_for_status()
        report['admin_recheck'] = response.json()
        response = await client.get('/api/admin/reviews', headers={'X-Admin-Token':settings.admin_token})
        response.raise_for_status()
        report['queue_processing'] = response.json()['processing']
        async with AsyncSessionLocal() as db:
            original = await db.get(LowConfidenceQuestion,55)
            report['original_source_55'] = {'status':original.processing_status,'review_id':original.matched_review_id} if original else None
    report['passed'] = all(c['passed'] for c in report['cases'])
    Path('reports/ch09/stability-20261112-live.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    await engine.dispose()
    assert report['passed'], 'See stability-20261112-live.json'


if __name__ == '__main__':
    asyncio.run(main())
