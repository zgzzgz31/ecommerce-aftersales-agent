"""Read-only admin smoke checks and a labeled live intent sample.

Does not approve/reject reviews, create tickets, or publish knowledge.
"""

import asyncio
import json
from pathlib import Path

import httpx

from app.config import settings
from app.workflow.intent import IntentClassifier


async def main():
    headers = {'X-Admin-Token': settings.admin_token}
    report = {'admin': {}, 'intent_sample': []}
    async with httpx.AsyncClient(base_url='http://127.0.0.1:8000', timeout=40) as client:
        for status in ('待审', '通过', '驳回', '全部'):
            response = await client.get('/api/admin/reviews', params={'status': status}, headers=headers)
            response.raise_for_status()
            data = response.json()
            assert all(row['review_status'] == status for row in data['items']) if status != '全部' else True
            report['admin'][status] = {'displayed': len(data['items']), 'counts': data['counts']}
            if status == '待审' and data['items']:
                row = data['items'][0]
                detail = (await client.get(f"/api/admin/reviews/{row['id']}", headers=headers)).json()
                assert detail['id'] == row['id'] and isinstance(detail['evidence'], list)
                report['admin']['detail'] = {'id': row['id'], 'source_count': len(detail['evidence']), 'has_suggestion': bool(detail['ai_suggested_answer'])}
        assert (await client.get('/api/admin/reviews')).status_code == 401
    classifier = IntentClassifier()
    cases = [
        ('你好，帮我查订单1001', 'order'),
        ('shipping status of order 1001', 'logistics'),
        ('你们有没有火星物流服务？', 'product_consultation'),
        ('商品还没收到，我能退吗？', 'refund_return'),
        ('商品坏了，我想退款但也想换货', 'refund_return'),
        ('退换货政策是什么', 'refund_return'),
        ('保修期有多久', 'product_consultation'),
        ('帮我预测明天股票涨跌', 'other'),
        ('你好', 'chitchat'),
    ]
    for query, expected in cases:
        result = await asyncio.to_thread(classifier.classify, query)
        report['intent_sample'].append({'query': query, 'expected': expected, 'actual': result.intent, 'confidence': result.confidence, 'passed': result.intent == expected})
        print(json.dumps(report['intent_sample'][-1], ensure_ascii=True), flush=True)
    report['passed'] = all(row['passed'] for row in report['intent_sample'])
    path = Path('reports/ch09/operations-console-smoke.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    assert report['passed'], 'See operations-console-smoke.json for failed labeled cases'


if __name__ == '__main__':
    asyncio.run(main())
