"""Context logging and startup safety checks.

The context projections are useful only when they describe the messages that
were actually sent to a model.  This module keeps that instrumentation in one
place and applies a conservative redaction boundary before writing a file.
"""

from __future__ import annotations

import json
import logging
import re
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Sequence

from langchain_core.messages import BaseMessage, ToolMessage

from app.services.token_budget import ContextBudget, ContextBudgetCalculator, TokenEstimator


logger = logging.getLogger(__name__)

_FILE_HANDLER_MARKER = "_mewhelp_context_file_handler"
_SECRET_PATTERNS = (
    # OpenAI style keys and common bearer/token/password assignments.
    (re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"), "Bearer [REDACTED]"),
    (re.compile(r"(?i)(api[_ -]?key|token|secret|password|credential)\s*[:=]\s*([^\s,;]+)"), r"\1=[REDACTED]"),
)


def configure_context_file_logging(
    path: str | Path = "log/app.log",
    *,
    level: int = logging.INFO,
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 3,
) -> logging.Handler:
    """Install one UTF-8 rotating handler on the application root logger."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    for handler in root.handlers:
        if getattr(handler, _FILE_HANDLER_MARKER, False):
            return handler
    handler = RotatingFileHandler(
        target,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    setattr(handler, _FILE_HANDLER_MARKER, True)
    handler.setLevel(level)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    root.addHandler(handler)
    if root.level == logging.NOTSET or root.level > level:
        root.setLevel(level)
    return handler


def _redact_text(value: Any) -> str:
    text = str(value or "")
    for pattern, replacement in _SECRET_PATTERNS:
        text = pattern.sub(replacement, text)
    return text


def _message_record(message: BaseMessage) -> dict[str, Any]:
    # Tool payloads can contain customer data or credentials.  The projection
    # still records that a tool message was present without copying its body.
    if isinstance(message, ToolMessage) or getattr(message, "type", None) == "tool":
        return {
            "role": "tool",
            "name": _redact_text(getattr(message, "name", None) or "unknown"),
            "content": "[REDACTED_TOOL_RESULT]",
        }
    content = getattr(message, "content", "")
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False, default=str)
    return {
        "role": str(getattr(message, "type", "message")),
        "content": _redact_text(content),
    }


def context_payload(
    messages: Sequence[BaseMessage],
    estimator: Any,
    *,
    conversation_id: int | None = None,
    summary_upto_msg_id: int | None = None,
    layer1_from_msg_id: int | None = None,
) -> dict[str, Any]:
    """Build the stable, JSON serializable payload used by context events."""

    estimate = getattr(estimator, "estimate_messages", None)
    tokens = int(estimate(messages)) if callable(estimate) else 0
    return {
        "conversation_id": conversation_id,
        "message_count": len(messages),
        "tokens": tokens,
        "summary_upto_msg_id": summary_upto_msg_id,
        "layer1_from_msg_id": layer1_from_msg_id,
        "messages": [_message_record(message) for message in messages],
    }


def log_context(
    event: str,
    messages: Sequence[BaseMessage],
    estimator: Any | None = None,
    *,
    conversation_id: int | None = None,
    summary_upto_msg_id: int | None = None,
    layer1_from_msg_id: int | None = None,
    log: logging.Logger | None = None,
) -> dict[str, Any]:
    """Log one exact projection snapshot and return the emitted payload."""

    estimator = estimator or TokenEstimator()
    payload = context_payload(
        messages,
        estimator,
        conversation_id=conversation_id,
        summary_upto_msg_id=summary_upto_msg_id,
        layer1_from_msg_id=layer1_from_msg_id,
    )
    (log or logger).info("%s %s", event, json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return payload


def validate_startup_budget(
    *,
    model_context_window: int,
    max_output_tokens: int,
    context_safety_margin: int,
    system_tokens: int,
    current_user_tokens: int,
    evidence_tokens: int = 0,
    summary_tokens: int = 0,
    react_peak_tokens: int = 0,
    estimator: Any | None = None,
    log: logging.Logger | None = None,
    raise_on_error: bool = False,
) -> ContextBudget:
    """Validate that the required non-history overhead can fit one turn."""

    budget = ContextBudgetCalculator(
        model_context_window=model_context_window,
        max_output_tokens=max_output_tokens,
        context_safety_margin=context_safety_margin,
        estimator=estimator or TokenEstimator(),
    ).calculate(
        system_tokens=system_tokens,
        current_user_tokens=current_user_tokens,
        evidence_tokens=evidence_tokens,
        summary_tokens=summary_tokens,
        react_peak_tokens=react_peak_tokens,
    )
    target = log or logger
    if budget.fits_one_turn:
        target.info(
            "context_budget_validation status=ok history_tokens=%s layer1_tokens=%s layer2_tokens=%s",
            budget.history_tokens,
            budget.layer1_tokens,
            budget.layer2_tokens,
        )
    else:
        target.error(
            "context_budget_validation status=error reason=%s model_context_window=%s",
            budget.reason,
            model_context_window,
        )
        if raise_on_error:
            raise ValueError(budget.reason)
    return budget


__all__ = [
    "configure_context_file_logging",
    "context_payload",
    "log_context",
    "validate_startup_budget",
]
