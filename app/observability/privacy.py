"""Sanitization boundary for data exported to observability providers."""

from __future__ import annotations

import re
from collections.abc import Mapping

from app.knowledge.privacy import redact_pii

_SECRETS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"),
    re.compile(r"(?i)\b(api[_ -]?key|token|secret|password|credential)\s*[:=]\s*([^\s,;]+)"),
)
_ADDRESS = re.compile(r"(?i)\b\d{1,6}\s+[\w.'-]+(?:\s+[\w.'-]+){0,5}\s+(?:street|st|avenue|ave|road|rd|boulevard|blvd|lane|ln)\b(?:,?\s*[\w .'-]+)?")
_SENSITIVE_FIELD = re.compile(
    r"(?i)(?:api.?key|password|passwd|secret|credential|authorization|"
    r"access.?token|refresh.?token|auth.?token|phone|mobile|email|"
    r"address|postal.?code|ssn)"
)


def _sanitize_string(value: str) -> str:
    value = redact_pii(value)
    value = _ADDRESS.sub("[ADDRESS]", value)
    for pattern in _SECRETS:
        value = pattern.sub("[REDACTED_SECRET]", value)
    return value


def sanitize_trace_value(value: object) -> object:
    """Return JSON-compatible data with PII and credentials removed."""
    if isinstance(value, str):
        return _sanitize_string(value)
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, Mapping):
        return {
            str(key): (
                "[REDACTED_SENSITIVE_FIELD]"
                if _is_sensitive_field(key)
                else sanitize_trace_value(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [sanitize_trace_value(item) for item in value]
    if hasattr(value, "model_dump"):
        try:
            return sanitize_trace_value(value.model_dump(mode="json"))
        except Exception:
            return "[UNSERIALIZABLE]"
    return _sanitize_string(str(value))


def _is_sensitive_field(key: object) -> bool:
    normalized = re.sub(r"[^a-z0-9]+", "_", str(key).lower()).strip("_")
    return normalized == "token" or _SENSITIVE_FIELD.search(normalized) is not None
