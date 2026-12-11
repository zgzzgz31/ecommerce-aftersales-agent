from datetime import datetime, timezone
from types import SimpleNamespace

import httpx
import pytest

from app.observability.intent_callback import IntentCallbackMixin
from app.observability.metrics import LangfuseMetricsClient
from app.workflow.graph import update_trace_intent


def test_final_intent_reaches_root_active_node_and_future_children_without_cross_request_leak():
    class Base:
        def __init__(self):
            self.runs = {}

        def _attach_observation(self, run_id, observation):
            self.runs[run_id] = observation

    class Callback(IntentCallbackMixin, Base):
        pass

    def observation():
        updates, traces = [], []
        return SimpleNamespace(update=lambda **kw: updates.append(kw), update_trace=lambda **kw: traces.append(kw), updates=updates, traces=traces)

    first, second = Callback(), Callback()
    first.configure_intent('session1', 'pending')
    second.configure_intent('session2', 'pending')
    root, classifier, other_root = observation(), observation(), observation()
    first._attach_observation('root', root)
    first._attach_observation('classifier', classifier)
    second._attach_observation('other_root', other_root)
    update_trace_intent(first, 'refund_return', {'session_id': 'session1'})
    future = observation()
    first._attach_observation('future', future)
    for item in (root, classifier, future):
        assert item.updates[-1]['metadata']['intent'] == 'refund_return'
        assert item.traces[-1]['session_id'] == 'session1'
    assert other_root.updates[-1]['metadata']['intent'] == 'pending'
    assert other_root.traces[-1]['session_id'] == 'session2'


@pytest.mark.asyncio
async def test_usage_counts_zero_token_requests_and_distinguishes_missing_from_other():
    rows = [
        {'traceId': 'chat', 'type': 'CHAIN', 'metadata': {'intent': 'chitchat'}},
        {'traceId': 'unknown', 'type': 'CHAIN', 'metadata': {'intent': 'other'}},
        {'traceId': 'missing', 'type': 'GENERATION', 'usageDetails': {'input': 20, 'output': 5}},
        {'traceId': 'refund', 'type': 'CHAIN', 'metadata': {'intent': 'other'}},
        {'traceId': 'refund', 'name': 'classify_intent', 'type': 'CHAIN', 'parentObservationId': 'root', 'metadata': {'intent': 'refund_return'}},
        {'traceId': 'refund', 'type': 'GENERATION', 'parentObservationId': 'c', 'usageDetails': {'input': 40, 'output': 10}},
    ]
    client = LangfuseMetricsClient('https://test', 'pk', 'sk', transport=httpx.MockTransport(lambda _: httpx.Response(200, json={'data': rows})))
    items = await client.aggregate_usage(datetime(2026, 11, 4, tzinfo=timezone.utc), datetime(2026, 11, 5, tzinfo=timezone.utc), detailed=True)
    groups = {item['intent']: item for item in items}
    assert groups['chitchat']['requests'] == 1
    assert groups['chitchat']['llm_calls'] == groups['chitchat']['total_tokens'] == 0
    assert groups['other']['requests'] == 1
    assert groups['unclassified']['total_tokens'] == 25
    assert groups['unclassified']['cost'] is None
    assert groups['refund_return']['requests'] == 1
    assert groups['refund_return']['total_tokens'] == 50
    assert groups['refund_return']['label'] == '退款退货'
    assert sum(item['token_share'] for item in items) == pytest.approx(1)
