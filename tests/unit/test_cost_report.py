from datetime import datetime, timezone, timedelta
import json

import pytest


@pytest.mark.asyncio
async def test_cost_report_aggregates_real_range_and_persists_without_read_query(tmp_path):
    from app.observability.cost_report import CostReportService
    class Metrics:
        calls = 0
        async def aggregate_usage(self, start, end, **kwargs):
            self.calls += 1
            return [dict(intent='refund', label='退款退货', requests=2, llm_calls=4, input_tokens=70, output_tokens=30, total_tokens=100, cost=None),
                    dict(intent='order', label='订单', requests=1, llm_calls=1, input_tokens=15, output_tokens=5, total_tokens=20, cost=.01)]
    client = Metrics()
    service = CostReportService(tmp_path / 'report.json')
    assert service.read()['status'] == 'not_generated'
    end = datetime.now(timezone.utc)
    report = await service.rebuild(client, end-timedelta(days=1), end)
    assert report['summary']['requests'] == 3
    assert report['summary']['total_tokens'] == 120
    assert report['summary']['cost'] is None
    assert report['summary']['highest_intent'] == 'refund'
    assert report['items'][0]['average_tokens'] == 50
    assert report['items'][0]['token_share'] == pytest.approx(100/120)
    assert report['range']['to'] == end.isoformat()
    assert service.read() == json.loads(json.dumps(report))
    assert client.calls == 1


@pytest.mark.asyncio
async def test_failed_report_rebuild_keeps_previous_file_and_rejects_bad_ranges(tmp_path):
    from app.observability.cost_report import CostReportService
    from app.observability.metrics import MetricsUnavailable
    class Broken:
        async def aggregate_usage(self, *args, **kwargs):
            raise MetricsUnavailable('failed')
    path = tmp_path/'report.json'
    path.write_text('{"status":"ok","items":[]}', encoding='utf-8')
    service = CostReportService(path)
    now = datetime.now(timezone.utc)
    with pytest.raises(MetricsUnavailable):
        await service.rebuild(Broken(), now-timedelta(days=1), now)
    assert service.read() == {'status':'ok','items':[]}
    with pytest.raises(MetricsUnavailable):
        await service.rebuild(Broken(), now, now-timedelta(days=1))
    assert list(tmp_path.iterdir()) == [path]
