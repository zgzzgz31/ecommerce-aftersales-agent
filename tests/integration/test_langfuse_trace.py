"""Opt-in live trace smoke test; requires a running configured Langfuse service."""

import pytest

from app.config import settings
from app.observability.langfuse import build_langfuse_handler


@pytest.mark.skipif(
    not (settings.langfuse_enabled and settings.langfuse_public_key and settings.langfuse_secret_key),
    reason="Langfuse is not configured for live trace inspection",
)
def test_langfuse_handler_can_be_constructed_for_live_trace():
    callback = build_langfuse_handler(settings)
    assert callback is not None
