"""Read-only, labeled retrieval audit of the current authoritative knowledge.

python -m scripts.audit_knowledge_recall [--resume]
Does not create pool rows, publish knowledge, adjust thresholds or judge faithfulness.
"""

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

from sqlalchemy import select

from app.config import settings
from app.database import AsyncSessionLocal, engine
from app.evaluation.metrics import recall_at, mrr_at
from app.evaluation.runner import load_dataset, STRATEGIES
from app.knowledge.query_understanding import QueryUnderstandingService
from app.knowledge.retrieval import RetrievalService
from app.knowledge.runtime_client import KnowledgeRuntimeClient
from app.models.db_models import KnowledgeChunk
from app.workflow.nodes import WorkflowDependencies, confidence_gate
from app.workflow.state import create_initial_state


class CachedUnderstanding:
    """One actual model interpretation per case, shared by the four strategies."""

    def __init__(self):
        self.service = QueryUnderstandingService(fail_on_error=True)
        self.values = {}

    async def understand(self, query, allowed):
        if query not in self.values:
            self.values[query] = await self.service.understand(query, allowed)
        return self.values[query]


class DiscardPool:
    async def add(self, **_kwargs):
        pass


def aggregate(cases):
    result = {}
    for strategy in STRATEGIES:
        positive = [row['strategies'][strategy] for row in cases if row['answerable']]
        result[strategy] = {'case_count': len(positive)}
        for key in ('recall_at_1', 'recall_at_5', 'recall_at_10', 'mrr_at_10'):
            values = [row[key] for row in positive if row[key] is not None]
            result[strategy][key] = sum(values) / len(values) if values else None
    return result


def classify_issues(case):
    result = case['strategies']['hybrid_rerank']
    issues = []
    if case['answerable']:
        if result['recall_at_10'] < 1:
            issues.append('库内证据漏召回')
        else:
            # A two-source question cannot have Recall@1=1. Its ideal ranks
            # are 1 and 2; do not mislabel that as a retrieval defect.
            expected = set(case['expected_ids'])
            top = {item['chunk_id'] for item in result['evidence'][:len(expected)]}
            if not expected.issubset(top):
                issues.append('库内证据排名靠后')
        if not case['gate']['accepted']:
            issues.append('有答案但机械闸拒绝')
    elif case['gate']['accepted']:
        issues.append('库外控制机械闸放行，需生成自评检查')
    return issues


def write_report(report, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    lines = ['# 当前知识库真实召回排查', '',
             f"状态：{report['status']}；已测 {len(report['cases'])}/{report['dataset_size']}；MySQL 正式知识 {len(report['knowledge'])} 条。",
             '', '四策略共用每题同一次真实 Query 理解，执行生产 RetrievalService。指标按标注原文匹配，不拿相关性分冒充 Recall。',
             '闸通过/拒绝仅为现有机械置信度检查，不含生成自评或最终答案质量；后续须真实聊天回放。', '',
             '| 策略 | Recall@1 | Recall@5 | Recall@10 | MRR@10 |', '|---|---:|---:|---:|---:|']
    for name, values in report.get('overall', {}).items():
        lines.append('| ' + name + ' | ' + ' | '.join(f'{values[k]:.3f}' for k in ('recall_at_1','recall_at_5','recall_at_10','mrr_at_10')) + ' |')
    lines += ['', '## 实测薄弱案例', '', '| 题号 | 原话 | 应命中 chunk | 实际 Top chunk | 判断 |', '|---|---|---|---|---|']
    for case in report['cases']:
        if not case['issues']:
            continue
        hits = case['strategies']['hybrid_rerank']['evidence']
        lines.append(f"| {case['id']} | {case['query']} | {case['expected_ids']} | {[h['chunk_id'] for h in hits]} | {', '.join(case['issues'])} |")
    output.with_suffix('.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


async def run(args):
    cases, digest = load_dataset(args.dataset)
    async with AsyncSessionLocal() as session:
        knowledge = list((await session.scalars(select(KnowledgeChunk).where(
            KnowledgeChunk.vectorize_status == 'done').order_by(KnowledgeChunk.id))).all())
        snapshot = [{key: getattr(row, key) for key in ('id','category','questions','answer','section_path')} for row in knowledge]
    kb_digest = hashlib.sha256(json.dumps(snapshot, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    report = {'status':'running', 'started_at':datetime.now(timezone.utc).isoformat(),
              'dataset':str(args.dataset), 'dataset_sha256':digest, 'knowledge_sha256':kb_digest,
              'knowledge':snapshot, 'dataset_size':len(cases), 'cases':[],
              'settings':{key:getattr(settings,key) for key in ('knowledge_dense_top_k','knowledge_bm25_top_k',
                  'knowledge_rerank_top_k','knowledge_rerank_min_score','knowledge_confidence_top1_min_score',
                  'knowledge_confidence_min_evidence_count','knowledge_confidence_min_score_margin')}}
    if args.resume and args.output.exists():
        previous = json.loads(args.output.read_text(encoding='utf-8'))
        if any(previous.get(key) != report[key] for key in ('dataset_sha256','knowledge_sha256','settings')):
            raise ValueError('Cannot resume across a dataset, knowledge or configuration change')
        report = previous
        report['status'] = 'running'
    understanding = CachedUnderstanding()
    deps = WorkflowDependencies(classifier=None, retrieval_service_factory=lambda:None,
        agent_runner=None, low_confidence_repository=DiscardPool(), model=None, event_logger=None)
    try:
        async with KnowledgeRuntimeClient(settings.knowledge_runtime_url, settings.knowledge_runtime_timeout_seconds) as runtime:
            for case in cases[len(report['cases']):]:
                started = time.monotonic()
                expected = set()
                for selector in case.ground_truth:
                    matches = [row.id for row in knowledge if (row.section_path or '').endswith(selector.section_path_suffix)
                               and selector.answer_contains in row.answer]
                    if not matches:
                        raise ValueError(f'{case.case_id}: ground truth not present in current knowledge')
                    expected.update(matches)
                row = {'id':case.case_id,'bucket':case.bucket,'query':case.query,'answerable':case.answerable,
                       'expected_ids':sorted(expected),'expected_facts':list(case.expected_facts),'strategies':{}}
                async with AsyncSessionLocal() as session:
                    service = RetrievalService(session, runtime, understanding, settings.knowledge_dense_top_k,
                        settings.knowledge_bm25_top_k, settings.knowledge_rerank_top_k, settings.knowledge_rerank_min_score)
                    for strategy in STRATEGIES:
                        result = await service.query(case.query, strategy=strategy)
                        if result.status == 'unavailable':
                            raise RuntimeError('Retrieval unavailable; not a valid recall observation')
                        ids = [item.chunk_id for item in result.evidence]
                        row['strategies'][strategy] = {'status':result.status,'reason':result.reason,
                            'evidence':[item.model_dump(mode='json') for item in result.evidence],
                            **{f'recall_at_{k}':recall_at(ids,expected,k) for k in (1,5,10)},'mrr_at_10':mrr_at(ids,expected,10)}
                        if strategy == 'hybrid_rerank':
                            state = create_initial_state(session_id='read-only-recall-audit',conversation_id=0,raw_message=case.query)
                            state['knowledge_result'] = result.model_dump(mode='json')
                            gate = await confidence_gate(state,deps)
                            row['gate'] = {'reason':gate.get('confidence_reason'), 'features':gate['confidence_features'],
                                           'accepted':gate['confidence_reason'] is None}
                understood = understanding.values[case.query]
                row['understanding'] = understood.model_dump(mode='json')
                reranked = row['strategies']['hybrid_rerank']
                row['issues'] = classify_issues(row)
                row['duration_seconds'] = round(time.monotonic()-started,3)
                report['cases'].append(row)
                report['overall'] = aggregate(report['cases'])
                write_report(report,args.output)
                print(json.dumps({'done':len(report['cases']),'id':case.case_id,'issues':row['issues'],
                                  'top':[e['chunk_id'] for e in reranked['evidence'][:3]]},ensure_ascii=True),flush=True)
        report['by_bucket'] = {bucket:aggregate([row for row in report['cases'] if row['bucket']==bucket])
                               for bucket in dict.fromkeys(row['bucket'] for row in report['cases'])}
        report['status'] = 'complete'
        report['completed_at'] = datetime.now(timezone.utc).isoformat()
        write_report(report,args.output)
    except Exception as error:
        report['status'] = 'failed'
        report['error_class'] = type(error).__name__
        write_report(report,args.output)
        raise


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=Path('evals/ch09/current-kb-recall-v1.jsonl'))
    parser.add_argument('--output',type=Path,default=Path('reports/ch09/knowledge-recall-audit.json'))
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    try:
        await run(args)
    finally:
        await engine.dispose()


if __name__ == '__main__':
    asyncio.run(main())
