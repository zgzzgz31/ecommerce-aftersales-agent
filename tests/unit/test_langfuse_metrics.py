from datetime import datetime, timedelta, timezone

import httpx
import pytest


@pytest.mark.asyncio
async def test_classifier_intent_overrides_initial_other_metadata_for_whole_trace():
    from app.observability.metrics import LangfuseMetricsClient
    rows = [
        {"traceId": "t", "name": "LangGraph", "type": "CHAIN", "metadata": {"intent": "other"}},
        {"traceId": "t", "name": "classify_intent", "parentObservationId": "root", "type": "CHAIN", "metadata": {"intent": "refund_return"}},
        {"traceId": "t", "type": "GENERATION", "parentObservationId": "agent", "metadata": {"intent": "other"}, "usageDetails": {"input": 10, "output": 5}},
    ]
    async def handler(request):
        assert "basic" in request.url.params["fields"]
        return httpx.Response(200, json={"data": rows})
    client = LangfuseMetricsClient("https://test", "pk", "sk", transport=httpx.MockTransport(handler))
    result = await client.aggregate_usage(datetime(2026, 11, 4, tzinfo=timezone.utc), datetime(2026, 11, 5, tzinfo=timezone.utc))
    assert result[0]["intent"] == "refund_return"
    assert result[0]["total_tokens"] == 15


@pytest.mark.asyncio
async def test_aggregates_only_generations_using_root_intent_and_keeps_missing_cost_null():
    from app.observability.metrics import LangfuseMetricsClient

    observations = [
        {
            "id": "root-a",
            "traceId": "trace-a",
            "type": "SPAN",
            "metadata": {"intent": "returns"},
            "usage": {"input": 999, "output": 999, "total": 1998},
            "totalCost": 9.99,
        },
        {
            "id": "gen-a",
            "traceId": "trace-a",
            "type": "GENERATION",
            "metadata": {"intent": "wrong-child-value"},
            "usageDetails": {"input": 12, "output": 5},
            "totalCost": 0.004,
        },
        {
            "id": "gen-b",
            "traceId": "trace-a",
            "type": "GENERATION",
            "metadata": {},
            "usageDetails": {"input": 3, "output": 2, "total": 8},
        },
        {
            "id": "gen-c",
            "traceId": "trace-b",
            "type": "GENERATION",
            "metadata": {"intent": "handoff"},
            "usageDetails": {"input": 40, "output": 10, "total": 55},
            "costDetails": {"total": 0.01},
        },
        {
            "id": "span-c",
            "traceId": "trace-b",
            "type": "SPAN",
            "metadata": {"intent": "handoff"},
            "usageDetails": {"input": 400, "output": 100, "total": 500},
        },
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/public/v2/observations"
        return httpx.Response(200, json={"data": observations, "meta": {"nextCursor": None}})

    client = LangfuseMetricsClient(
        "https://langfuse.example",
        "public-key",
        "secret-key",
        transport=httpx.MockTransport(handler),
    )
    result = await client.aggregate_usage(
        datetime(2026, 10, 1, tzinfo=timezone.utc),
        datetime(2026, 10, 2, tzinfo=timezone.utc),
    )

    assert result == [
        {"intent": "handoff", "input_tokens": 40, "output_tokens": 10, "total_tokens": 55, "cost": 0.01},
        {"intent": "returns", "input_tokens": 15, "output_tokens": 7, "total_tokens": 25, "cost": None},
    ]


@pytest.mark.asyncio
async def test_uses_cursor_pages_and_sends_only_bounded_observation_query():
    from app.observability.metrics import LangfuseMetricsClient

    requests = []
    pages = [
        {"data": [{"traceId": "t1", "type": "GENERATION", "metadata": {"intent": "faq"}, "usageDetails": {"input": 2, "output": 1, "total": 3}, "totalCost": 0.2}], "meta": {"nextCursor": "next-page"}},
        {"data": [{"traceId": "t2", "type": "GENERATION", "metadata": {"intent": "faq"}, "usageDetails": {"input": 4, "output": 2, "total": 6}, "totalCost": 0.3}], "meta": {"nextCursor": None}},
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json=pages[len(requests) - 1])

    client = LangfuseMetricsClient(
        "https://langfuse.example",
        "public-key",
        "secret-key",
        transport=httpx.MockTransport(handler),
    )
    result = await client.aggregate_usage(
        datetime(2026, 10, 1, tzinfo=timezone.utc),
        datetime(2026, 10, 2, tzinfo=timezone.utc),
    )

    assert len(requests) == 2
    assert requests[0].url.params.get("fromStartTime") == "2026-10-01T00:00:00+00:00"
    assert requests[0].url.params.get("toStartTime") == "2026-10-02T00:00:00+00:00"
    assert int(requests[0].url.params["limit"]) <= 1000
    assert "fields" in requests[0].url.params
    assert requests[0].url.params.get("cursor") is None
    assert requests[1].url.params["cursor"] == "next-page"
    assert result == [{"intent": "faq", "input_tokens": 6, "output_tokens": 3, "total_tokens": 9, "cost": 0.5}]


@pytest.mark.asyncio
async def test_rejects_inverted_or_overlong_range_before_request():
    from app.observability.metrics import LangfuseMetricsClient, MetricsUnavailable

    calls = []

    async def handler(_request: httpx.Request) -> httpx.Response:
        calls.append(True)
        return httpx.Response(200, json={"data": []})

    client = LangfuseMetricsClient("https://langfuse.example", "pk", "sk", transport=httpx.MockTransport(handler))
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    with pytest.raises(MetricsUnavailable, match="range"):
        await client.aggregate_usage(start + timedelta(days=1), start)
    with pytest.raises(MetricsUnavailable, match="range"):
        await client.aggregate_usage(start, start + timedelta(days=32))
    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["timeout", "status"])
async def test_maps_timeout_and_non_success_status_to_unavailable(failure):
    from app.observability.metrics import LangfuseMetricsClient, MetricsUnavailable

    async def handler(_request: httpx.Request) -> httpx.Response:
        if failure == "timeout":
            raise httpx.ReadTimeout("private endpoint detail")
        return httpx.Response(503, text="private upstream body")

    client = LangfuseMetricsClient("https://langfuse.example", "pk", "sk", transport=httpx.MockTransport(handler))
    with pytest.raises(MetricsUnavailable) as error:
        await client.aggregate_usage(
            datetime(2026, 10, 1, tzinfo=timezone.utc),
            datetime(2026, 10, 2, tzinfo=timezone.utc),
        )
    assert "private" not in str(error.value)


@pytest.mark.asyncio
async def test_stops_when_page_cap_is_reached(monkeypatch):
    from app.observability import metrics

    monkeypatch.setattr(metrics, "MAX_PAGES", 1)

    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": [], "meta": {"nextCursor": "another-page"}})

    client = metrics.LangfuseMetricsClient(
        "https://langfuse.example",
        "pk",
        "sk",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(metrics.MetricsUnavailable, match="page limit"):
        await client.aggregate_usage(
            datetime(2026, 10, 1, tzinfo=timezone.utc),
            datetime(2026, 10, 2, tzinfo=timezone.utc),
        )


@pytest.mark.asyncio
async def test_rejects_observations_response_without_data_field():
    from app.observability.metrics import LangfuseMetricsClient, MetricsUnavailable

    async def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"meta": {"nextCursor": None}})

    client = LangfuseMetricsClient(
        "https://langfuse.example",
        "pk",
        "sk",
        transport=httpx.MockTransport(handler),
    )
    with pytest.raises(MetricsUnavailable, match="invalid observations page"):
        await client.aggregate_usage(
            datetime(2026, 10, 1, tzinfo=timezone.utc),
            datetime(2026, 10, 2, tzinfo=timezone.utc),
        )


@pytest.mark.asyncio
async def test_passes_configured_timeout_to_httpx_transport():
    from app.observability.metrics import LangfuseMetricsClient

    observed_timeout = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        observed_timeout.update(request.extensions["timeout"])
        return httpx.Response(200, json={"data": [], "meta": {"nextCursor": None}})

    client = LangfuseMetricsClient(
        "https://langfuse.example",
        "pk",
        "sk",
        timeout_seconds=2.5,
        transport=httpx.MockTransport(handler),
    )
    await client.aggregate_usage(
        datetime(2026, 10, 1, tzinfo=timezone.utc),
        datetime(2026, 10, 2, tzinfo=timezone.utc),
    )
    assert set(observed_timeout.values()) == {2.5}
