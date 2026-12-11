"""Langfuse callback construction and safe request metadata."""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from app.observability.privacy import sanitize_trace_value

logger = logging.getLogger(__name__)


def _create_callback(settings: Any):
    from langfuse import Langfuse, get_client
    from langfuse.langchain import CallbackHandler
    from app.observability.intent_callback import IntentCallbackMixin

    class IntentCallback(IntentCallbackMixin, CallbackHandler):
        pass

    if isinstance(settings, Mapping):
        values = (settings.get("langfuse_public_key"), settings.get("langfuse_secret_key"), settings.get("langfuse_host"))
    else:
        values = (settings.langfuse_public_key, settings.langfuse_secret_key, settings.langfuse_host)
    def mask(*, data, **kwargs):
        try:
            return sanitize_trace_value(data)
        except Exception:
            return "[REDACTED_UNAVAILABLE]"

    Langfuse(
        public_key=values[0], secret_key=values[1], host=values[2],
        mask=mask,
    )
    get_client(public_key=values[0])
    return IntentCallback(public_key=values[0])


def build_langfuse_handler(settings: Any):
    """Create a sanitized callback, returning None on disabled or broken setup."""
    if isinstance(settings, Mapping):
        get = settings.get
    else:
        get = lambda name, default=None: getattr(settings, name, default)
    if not get("langfuse_enabled", False):
        return None
    if not get("langfuse_public_key") or not get("langfuse_secret_key"):
        return None
    try:
        handler = _create_callback(settings)
        handler.trace = lambda name, config, intent: _trace_config(config, intent, handler)
        return handler
    except Exception as exc:
        logger.warning("langfuse_callback_unavailable error_type=%s", type(exc).__name__)
        return None


def _trace_config(config: dict[str, Any], intent: str, handler: Any = None) -> dict[str, Any]:
    configurable = config.get("configurable", {})
    session_id = configurable.get("thread_id") or "unknown"
    result = dict(config)
    configure = getattr(handler, 'configure_intent', None)
    if callable(configure):
        configure(session_id, intent)
    if handler is not None:
        existing = result.get("callbacks")
        result["callbacks"] = [*(existing if isinstance(existing, (list, tuple)) else ([existing] if existing else [])), handler]
    metadata = dict(result.get("metadata") or {})
    metadata.update({
        "langfuse_session_id": str(session_id),
        "intent": intent,
        "langfuse_tags": [f"intent:{intent}"],
    })
    result["metadata"] = metadata
    return result


build_langfuse_handler.trace_config = _trace_config


def graph_runtime_config(config: dict[str, Any], intent: str, settings: Any) -> dict[str, Any]:
    """Bind Langfuse metadata and callbacks at the graph invocation boundary."""
    handler = build_langfuse_handler(settings)
    return _trace_config(config, intent, handler) if handler else config


def flush_langfuse() -> None:
    """Flush buffered observations without making shutdown depend on Langfuse."""
    try:
        from langfuse import get_client

        get_client().flush()
    except Exception as exc:
        logger.warning("langfuse_flush_failed error_type=%s", type(exc).__name__)
