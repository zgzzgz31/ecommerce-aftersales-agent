from datetime import datetime, timedelta, timezone

import pytest

from tests.integration.test_review_admin_api import admin_client

HEADERS = {'X-Admin-Token': 'test-admin-secret'}


@pytest.mark.asyncio
async def test_cost_report_read_is_authorized_and_never_queries_langfuse(admin_client, monkeypatch, tmp_path):
    import app.api.admin_routes as routes
    from app.observability.cost_report import CostReportService
    client, _ = admin_client
    monkeypatch.setattr(routes, 'CostReportService', lambda: CostReportService(tmp_path/'report.json'))
    async def forbidden(*args, **kwargs):
        raise AssertionError('Reading must not query Langfuse')
    monkeypatch.setattr(routes.LangfuseMetricsClient, 'aggregate_usage', forbidden)
    assert (await client.get('/api/admin/cost-report')).status_code == 401
    response = await client.get('/api/admin/cost-report', headers=HEADERS)
    assert response.status_code == 200 and response.json()['status'] == 'not_generated'
    config = (await client.get('/api/admin/confidence-config', headers=HEADERS)).json()
    assert config['current']['min_evidence_count'] >= 1
    now = datetime.now(timezone.utc)
    assert (await client.post('/api/admin/cost-report', headers=HEADERS, params={
        'from':now.isoformat(), 'to':(now-timedelta(days=1)).isoformat()})).status_code == 422
