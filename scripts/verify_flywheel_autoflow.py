"""Exercise live chat and the real worker; never normalize or publish directly."""
import asyncio
import json
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import httpx
from sqlalchemy import select

from app.config import settings
from app.database import AsyncSessionLocal, engine
from app.models.db_models import LowConfidenceQuestion, Conversation, Message


async def wait_sources(conversation_id, timeout=90):
    start = time.monotonic()
    while True:
        async with AsyncSessionLocal() as db:
            rows = list(await db.scalars(select(LowConfidenceQuestion).where(
                LowConfidenceQuestion.conversation_id == conversation_id)))
            result = [{'id': row.id, 'source': row.source,
                       'processing_status': row.processing_status,
                       'matched_review_id': row.matched_review_id,
                       'snapshot_count': len(row.retrieved_chunks or [])} for row in rows]
        if not rows or all(row['matched_review_id'] for row in result) or time.monotonic()-start > timeout:
            return result, round(time.monotonic()-start, 2)
        await asyncio.sleep(2)


async def main():
    run_id = uuid4().hex[:10]
    report = {'run_id': run_id, 'time': datetime.now().isoformat(), 'cases': []}
    headers = {'X-Admin-Token': settings.admin_token}
    async with httpx.AsyncClient(base_url='http://127.0.0.1:8000', timeout=150) as client:
        async with AsyncSessionLocal() as db:
            old = await db.get(LowConfidenceQuestion, 50)
            report['previously_stuck_source'] = {'id': old.id, 'status': old.processing_status,
                'matched_review_id': old.matched_review_id, 'attempts': old.processing_attempts} if old else None
        for index, query in enumerate(['你们快递支持配送到火星吗？', 'MEW-X200有IP68防水认证吗？', '电子产品保修期是多久？']):
            session_id = f'flywheel-check-{run_id}-{index}'
            visitor_id = f'flywheel-check-{run_id}'
            events = []
            async with client.stream('POST', '/api/chat/stream', json={
                'session_id': session_id, 'visitor_id': visitor_id, 'message': query}) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if line.startswith('data:'):
                        events.append(json.loads(line[5:]))
            answer = ''.join(event.get('content', '') for event in events if event.get('type') == 'chunk')
            errors = [event for event in events if event.get('type') == 'error']
            async with AsyncSessionLocal() as db:
                conv = await db.scalar(select(Conversation).where(Conversation.session_id == session_id))
                assistant = await db.scalar(select(Message).where(Message.conversation_id == conv.id,
                    Message.role == 'assistant').order_by(Message.id.desc()).limit(1))
            sources, elapsed = await wait_sources(conv.id)
            case = {'query': query, 'conversation_id': conv.id, 'answer': answer,
                    'errors': errors, 'sources': sources, 'worker_wait_seconds': elapsed}
            # A refusal to this answerable warranty question is a real quality
            # failure, suitable for testing the user-feedback entrance.
            if index == 2 and sources and assistant:
                feedback = await client.post('/api/feedback', json={
                    'message_id': assistant.id, 'visitor_id': visitor_id, 'rating': 'down'})
                feedback.raise_for_status()
                case['after_feedback'], case['feedback_wait_seconds'] = await wait_sources(conv.id)
            report['cases'].append(case)
            print(json.dumps(case, ensure_ascii=False), flush=True)
        response = await client.get('/api/admin/reviews', headers=headers)
        response.raise_for_status()
        data = response.json()
        report['queue'] = {'counts': data['counts'], 'processing': data['processing']}
        review_ids = {source['matched_review_id'] for case in report['cases']
                      for source in case.get('after_feedback', case['sources']) if source['matched_review_id']}
        report['details'] = []
        for review_id in sorted(review_ids):
            detail = (await client.get(f'/api/admin/reviews/{review_id}', headers=headers)).json()
            report['details'].append({'id': review_id, 'question': detail['normalized_question'],
                'occurrence_count': detail['occurrence_count'], 'source_count': len(detail['evidence'])})
    path = Path('reports/ch09/flywheel-autoflow-live.json')
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    await engine.dispose()
    assert report['previously_stuck_source']['status'] == 'done'
    assert all(not case['errors'] for case in report['cases'])
    assert all(case['sources'] for case in report['cases'])
    assert all(source['matched_review_id'] for case in report['cases']
               for source in case.get('after_feedback', case['sources']))
    entrances = {source['source'] for case in report['cases']
                 for source in case.get('after_feedback', case['sources'])}
    assert entrances == {'retrieval_low_conf', 'self_check', 'user_feedback'}, entrances
    assert report['cases'][0]['sources'][0]['matched_review_id'] == report['previously_stuck_source']['matched_review_id']


if __name__ == '__main__':
    asyncio.run(main())
