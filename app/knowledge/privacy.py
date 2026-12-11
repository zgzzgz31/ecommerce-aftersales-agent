"""PII detection and redaction for mined dialogue knowledge."""

from __future__ import annotations

import re
from collections.abc import Callable


_EMAIL_PATTERN = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+"
    r"@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"
)
_PHONE_PATTERN = re.compile(r"(?<!\d)(?:(?:\+?86)[ -]?)?1[3-9]\d{9}(?!\d)")
_ORDER_PATTERN = re.compile(
    r"(?P<label>订单(?:号|编号)?\s*[:：]?\s*)(?P<value>[A-Za-z0-9][A-Za-z0-9_-]{5,})"
)
_ADDRESS_PATTERN = re.compile(
    r"(?P<label>(?:收货地址|配送到|送到|送至|寄到|寄至|地址)\s*[:：]?\s*)"
    r"(?P<value>(?=[^，。；;！？!?\n]{2,}"
    r"(?:路|街|大道|巷|弄|小区|大厦|中心|公寓|栋|幢|单元|室|楼|座|村|镇))"
    r"[^，。；;！？!?\n]+)"
)

_PATTERNS: tuple[tuple[re.Pattern[str], str | Callable[[re.Match[str]], str]], ...] = (
    (_EMAIL_PATTERN, "[EMAIL]"),
    (_PHONE_PATTERN, "[PHONE]"),
    (_ORDER_PATTERN, lambda match: f"{match.group('label')}[ORDER_ID]"),
    (_ADDRESS_PATTERN, lambda match: f"{match.group('label')}[ADDRESS]"),
)


def redact_pii(text: str) -> str:
    """Replace supported concrete PII values while preserving business labels."""
    redacted = text
    for pattern, replacement in _PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def contains_pii(text: str) -> bool:
    """Return whether supported concrete PII remains in text."""
    return any(pattern.search(text) is not None for pattern, _ in _PATTERNS)
