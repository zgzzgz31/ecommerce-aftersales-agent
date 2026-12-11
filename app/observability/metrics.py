"""Bounded server-side aggregation of Langfuse generation usage."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

import httpx
from app.observability.intent_catalog import intent_description

PAGE_SIZE = 500
MAX_PAGES = 20
MAX_ROWS = PAGE_SIZE * MAX_PAGES
MAX_RANGE = timedelta(days=31)
REQUEST_TIMEOUT_SECONDS = 8.0
OBSERVATIONS_PATH = "/api/public/v2/observations"


class MetricsUnavailable(Exception):
    """Langfuse usage cannot be retrieved safely for this request."""


class LangfuseMetricsClient:
    def __init__(
        self,
        host: str,
        public_key: str,
        secret_key: str,
        *,
        timeout_seconds: float = REQUEST_TIMEOUT_SECONDS,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.host = host.rstrip("/")
        self.public_key = public_key
        self.secret_key = secret_key
        self.timeout_seconds = timeout_seconds
        self.transport = transport

    async def aggregate_usage(self, start: datetime, end: datetime, *, detailed: bool = False) -> list[dict[str, Any]]:
        _validate_range(start, end)
        observations = await self._fetch_observations(start, end)
        intents_by_trace: dict[str, str] = {}
        for row in observations:
            if row.get("type", "").upper() == "GENERATION":
                continue
            if row.get("parentObservationId") is not None:
                continue
            trace_id = row.get("traceId")
            intent = _intent(row.get("metadata"))
            if isinstance(trace_id, str) and intent:
                intents_by_trace[trace_id] = intent

        # The graph starts before classification, often with intent=other.
        # Some SDK versions only update the classifier observation, leaving
        # inherited metadata unchanged. Attribute every generation in that
        # trace (including the classifier itself) to its actual decision.
        for row in observations:
            if row.get("name") != "classify_intent":
                continue
            trace_id = row.get("traceId")
            intent = _intent(row.get("metadata"))
            if isinstance(trace_id, str) and intent:
                intents_by_trace[trace_id] = intent

        totals: dict[str, dict[str, Any]] = {}
        requests: dict[str, set[str]] = {}
        calls: dict[str, int] = {}
        if detailed:
            for row in observations:
                trace_id = row.get('traceId')
                if not isinstance(trace_id, str):
                    continue
                intent = intents_by_trace.get(trace_id) or _intent(row.get('metadata')) or 'unclassified'
                if row.get('parentObservationId') is None:
                    requests.setdefault(intent, set()).add(trace_id)
                    totals.setdefault(intent, {'input_tokens': 0, 'output_tokens': 0, 'total_tokens': 0, 'cost': 0.0, 'cost_complete': True})
        for row in observations:
            if row.get("type", "").upper() != "GENERATION":
                continue
            trace_id = row.get("traceId")
            root_intent = intents_by_trace.get(trace_id) if isinstance(trace_id, str) else None
            generation_intent = _intent(row.get("metadata"))
            intent = root_intent or generation_intent or 'unclassified'
            calls[intent] = calls.get(intent, 0) + 1
            if isinstance(trace_id, str):
                requests.setdefault(intent, set()).add(trace_id)
            bucket = totals.setdefault(
                intent,
                {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cost": 0.0, "cost_complete": True},
            )
            usage = _usage(row)
            bucket["input_tokens"] += usage[0]
            bucket["output_tokens"] += usage[1]
            bucket["total_tokens"] += usage[2]
            cost = _cost(row)
            if cost is None:
                bucket["cost_complete"] = False
            else:
                bucket["cost"] += cost

        result = [
            {
                "intent": intent,
                "input_tokens": values["input_tokens"],
                "output_tokens": values["output_tokens"],
                "total_tokens": values["total_tokens"],
                "cost": values["cost"] if values["cost_complete"] else None,
            }
            for intent, values in sorted(totals.items())
        ]
        if detailed:
            all_tokens = sum(item['total_tokens'] for item in result)
            for item in result:
                intent = item['intent']
                item.update(intent_description(intent))
                item['requests'] = len(requests.get(intent, set()))
                item['llm_calls'] = calls.get(intent, 0)
                item['token_share'] = item['total_tokens'] / all_tokens if all_tokens else 0.0
            result.sort(key=lambda item: (-item['total_tokens'], item['intent']))
        return result

    async def _fetch_observations(self, start: datetime, end: datetime) -> list[dict[str, Any]]:
        params: dict[str, str | int] = {
            "fromStartTime": start.isoformat(),
            "toStartTime": end.isoformat(),
            "limit": PAGE_SIZE,
            "fields": "core,basic,metadata,usage,trace_context",
        }
        rows: list[dict[str, Any]] = []
        seen_cursors: set[str] = set()
        try:
            async with httpx.AsyncClient(
                base_url=self.host,
                auth=(self.public_key, self.secret_key),
                timeout=httpx.Timeout(self.timeout_seconds),
                transport=self.transport,
            ) as client:
                for _ in range(MAX_PAGES):
                    response = await client.get(OBSERVATIONS_PATH, params=params)
                    response.raise_for_status()
                    payload = response.json()
                    page = payload.get("data") if isinstance(payload, dict) else None
                    if not isinstance(page, list) or any(not isinstance(item, dict) for item in page):
                        raise MetricsUnavailable("Langfuse returned an invalid observations page")
                    rows.extend(page)
                    if len(rows) > MAX_ROWS:
                        raise MetricsUnavailable("Langfuse usage row limit exceeded")
                    meta = payload.get("meta") or {}
                    cursor = meta.get("nextCursor") if isinstance(meta, dict) else None
                    if not cursor:
                        return rows
                    if not isinstance(cursor, str) or cursor in seen_cursors:
                        raise MetricsUnavailable("Langfuse returned an invalid pagination cursor")
                    seen_cursors.add(cursor)
                    params["cursor"] = cursor
                raise MetricsUnavailable("Langfuse usage page limit exceeded")
        except MetricsUnavailable:
            raise
        except (httpx.HTTPError, ValueError, TypeError, KeyError) as exc:
            raise MetricsUnavailable("Langfuse usage is temporarily unavailable") from exc


def _validate_range(start: datetime, end: datetime) -> None:
    if (
        start.tzinfo is None
        or end.tzinfo is None
        or start.utcoffset() is None
        or end.utcoffset() is None
        or end <= start
        or end - start > MAX_RANGE
    ):
        raise MetricsUnavailable("Requested usage range is unsupported")


def _intent(metadata: Any) -> str | None:
    if not isinstance(metadata, dict):
        return None
    value = metadata.get("intent")
    return value.strip()[:128] if isinstance(value, str) and value.strip() and value not in {'pending', 'unknown'} else None


def _usage(row: dict[str, Any]) -> tuple[int, int, int]:
    details = row.get("usageDetails")
    if not isinstance(details, dict):
        details = {}
    input_tokens = _nonnegative_int(row.get("inputUsage", details.get("input", details.get("input_tokens", 0))))
    output_tokens = _nonnegative_int(row.get("outputUsage", details.get("output", details.get("output_tokens", 0))))
    total = _nonnegative_int(row.get("totalUsage", details.get("total", details.get("total_tokens", input_tokens + output_tokens))))
    return input_tokens, output_tokens, total


def _nonnegative_int(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return 0
    return max(number, 0)


def _cost(row: dict[str, Any]) -> float | None:
    value = row.get("totalCost")
    if value is None:
        details = row.get("costDetails")
        value = details.get("total") if isinstance(details, dict) else None
        if value is None:
            input_cost = row.get("inputCost", details.get("input") if isinstance(details, dict) else None)
            output_cost = row.get("outputCost", details.get("output") if isinstance(details, dict) else None)
            if input_cost is not None and output_cost is not None:
                value = input_cost + output_cost
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)
