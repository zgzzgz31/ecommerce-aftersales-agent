"""Replay measured failures from the current knowledge audit through real chat.

python -m scripts.regenerate_flywheel_demo [--resume]
No canned examples, manufactured dislikes, invented occurrence counts or auto-approval.
Only the application's actual refusal/self-check can create a pool row.
"""

import argparse
import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from uuid import uuid4

import httpx
from sqlalchemy import select

from app.database import AsyncSessionLocal, engine
from app.jobs.runner import process_low_confidence_batch
from app.knowledge.review_normalization import ReviewNormalizationService
from app.models.db_models import Conversation, KnowledgeChunk, LowConfidenceQuestion, ReviewQueue, Message


def select_failures(audit, limit):
    if audit.get('status') != 'complete':
        raise ValueError('Finish the read-only audit before replaying failures')
    cases = [row for row in audit['cases'] if row['answerable'] and row['issues']]
    return sorted(cases, key=lambda row: (
        -int('库内证据漏召回' in row['issues']), -int(not row['gate']['accepted']), row['id']))[:limit]


async def run(args):
    audit = json.loads(args.audit.read_text(encoding='utf-8'))
    selected = select_failures(audit, args.max_cases)
    run_id = uuid4().hex[:12]
    report = {'status':'running','run_id':run_id,'started_at':datetime.now(timezone.utc).isoformat(),
              'audit':str(args.audit),'audit_sha256':hashlib.sha256(args.audit.read_bytes()).hexdigest(),
              'selected_cases':[row['id'] for row in selected],'cases':[]}
    if args.resume and args.output.exists():
        previous = json.loads(args.output.read_text(encoding='utf-8'))
        if previous['audit_sha256'] != report['audit_sha256'] or previous['selected_cases'] != report['selected_cases']:
            raise ValueError('Cannot resume a different audit/selection')
        report = previous
        run_id = report['run_id']
    visitor_id = f'kb-audit-{run_id}'
    try:
        async with httpx.AsyncClient(base_url='http://127.0.0.1:8000',timeout=180) as client:
            for case in selected[len(report['cases']):]:
                session_id = f'kb-audit-{run_id}-{case["id"]}'
                events = []
                async with AsyncSessionLocal() as db:
                    conv_id = await db.scalar(select(Conversation.id).where(Conversation.session_id==session_id))
                    message = await db.scalar(select(Message).where(Message.conversation_id==conv_id,
                        Message.role=='assistant').order_by(Message.id.desc()).limit(1)) if conv_id else None
                    if message:
                        events = [{'type':'chunk','content':message.content}, {'type':'done','assistant_message_id':message.id}]
                if not events:
                    async with client.stream('POST','/api/chat/stream',json={
                        'session_id':session_id,'visitor_id':visitor_id,'message':case['query']}) as response:
                        response.raise_for_status()
                        async for line in response.aiter_lines():
                            if line.startswith('data:'): events.append(json.loads(line[5:].strip()))
                errors = [event for event in events if event.get('type')=='error']
                if errors: raise RuntimeError(f'Chat failed for {case["id"]}; not a recall observation')
                answer = ''.join(event.get('content','') for event in events if event.get('type')=='chunk')
                async with AsyncSessionLocal.begin() as db:
                    conv = await db.scalar(select(Conversation).where(Conversation.session_id==session_id))
                    sources = list((await db.scalars(select(LowConfidenceQuestion).where(
                        LowConfidenceQuestion.conversation_id==conv.id))).all())
                    source_rows = []
                    for source in sources:
                        snapshot = source.retrieved_chunks or []
                        recalled = {row['chunk_id'] for row in snapshot if 'chunk_id' in row}
                        expected = set(case['expected_ids'])
                        diagnosis = ('已有原文已召回，检查置信度闸/生成自评，避免重复补库'
                            if expected.issubset(recalled) else '库内已有答案，本轮未召回全部对应原文，优先排查检索')
                        paths = list((await db.scalars(select(KnowledgeChunk.section_path).where(KnowledgeChunk.id.in_(expected)))).all())
                        suffix = f'；[召回实测 {case["id"]}] {diagnosis}。应命中原文 #{",".join(map(str,sorted(expected)))}：{" / ".join(paths)}'
                        if f'[召回实测 {case["id"]}]' not in (source.reason or ''):
                            source.reason = (source.reason or '') + suffix
                        source_rows.append({'id':source.id,'source':source.source,'reason':source.reason,
                            'snapshot_chunk_ids':sorted(recalled),'snapshot_count':len(snapshot)})
                    row = {'id':case['id'],'query':case['query'],'expected_ids':case['expected_ids'],
                           'audit_issues':case['issues'],'session_id':session_id,'conversation_id':conv.id,
                           'answer':answer,'sources':source_rows,
                           'stages':[event for event in events if event.get('type')=='workflow_stage'],
                           'note':'自然拒答入池' if sources else '本次聊天未自然入池；不人为点赞/点踩或强制造缺口'}
                report['cases'].append(row)
                args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
                print(json.dumps({'case':case['id'],'source_count':len(sources),'answer':answer},ensure_ascii=True),flush=True)
        report['batch'] = asdict(await process_low_confidence_batch(AsyncSessionLocal,ReviewNormalizationService(),limit=50))
        conv_ids = [row['conversation_id'] for row in report['cases']]
        async with AsyncSessionLocal() as db:
            sources = list((await db.scalars(select(LowConfidenceQuestion).where(LowConfidenceQuestion.conversation_id.in_(conv_ids)))).all())
            ids = sorted({row.matched_review_id for row in sources if row.matched_review_id is not None})
            reviews = list((await db.scalars(select(ReviewQueue).where(ReviewQueue.id.in_(ids)))).all())
            report['reviews'] = [{'id':row.id,'question':row.normalized_question,'occurrence_count':row.occurrence_count,
                                  'status':row.review_status,'suggested_answer':row.ai_suggested_answer} for row in reviews]
            report['source_count'] = len(sources)
        report['status'] = 'complete' if report['batch']['failed']==0 else 'normalization_failed'
        report['finished_at'] = datetime.now(timezone.utc).isoformat()
    finally:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--audit',type=Path,default=Path('reports/ch09/knowledge-recall-audit.json'))
    parser.add_argument('--output',type=Path,default=Path('reports/ch09/knowledge-recall-replay.json'))
    parser.add_argument('--max-cases',type=int,default=16)
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    if not 1 <= args.max_cases <= 100: parser.error('--max-cases must be 1..100')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    try:
        await run(args)
    finally:
        await engine.dispose()


if __name__ == '__main__':
    asyncio.run(main())
