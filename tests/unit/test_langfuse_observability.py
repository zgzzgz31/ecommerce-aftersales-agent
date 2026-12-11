import logging

import pytest

from app.observability.langfuse import build_langfuse_handler, graph_runtime_config
from app.observability.privacy import sanitize_trace_value


def test_sanitizer_recurses_through_trace_values():
    value = {
        "input": ["call 13800138000", {"address": "地址：北京市朝阳区国贸中心A座", "safe": "policy"}],
        "authorization": "Bearer abcdefghijklmnop",
        "key": "sk-abcdefghijklmnopqrstuvwxyz123456",
    }
    sanitized = sanitize_trace_value(value)
    text = repr(sanitized)
    assert "13800138000" not in text
    assert "朝阳区国贸中心" not in text
    assert "abcdefghijklmnop" not in text
    assert "abcdefghijklmnopqrstuvwxyz123456" not in text
    assert "policy" in text


def test_sanitizer_redacts_bare_values_under_sensitive_field_names():
    value = {
        "nested": [
            {"api_key": "my-private-key", "safe": "public value"},
            {"token": "bare-token-secret"},
            {"credentials": {"password": "plain-secret"}},
            {"address": "北京市朝阳区建国路88号"},
        ]
    }

    sanitized = sanitize_trace_value(value)

    assert "my-private-key" not in repr(sanitized)
    assert "bare-token-secret" not in repr(sanitized)
    assert "plain-secret" not in repr(sanitized)
    assert "北京市朝阳区建国路88号" not in repr(sanitized)
    assert sanitized["nested"][0]["safe"] == "public value"


@pytest.mark.parametrize("settings", [
    {"langfuse_enabled": False, "langfuse_public_key": "pk", "langfuse_secret_key": "sk"},
    {"langfuse_enabled": True, "langfuse_public_key": None, "langfuse_secret_key": None},
])
def test_handler_is_absent_when_disabled_or_unconfigured(settings):
    assert build_langfuse_handler(settings) is None


def test_handler_construction_failure_is_contained(monkeypatch, caplog):
    class BrokenSettings:
        langfuse_enabled = True
        langfuse_public_key = "pk"
        langfuse_secret_key = "sk"
        langfuse_host = "http://localhost:3000"

    def broken(*args, **kwargs):
        raise RuntimeError("secret-bearing failure")

    monkeypatch.setattr("app.observability.langfuse._create_callback", broken)
    with caplog.at_level(logging.WARNING):
        assert build_langfuse_handler(BrokenSettings()) is None
    assert "secret-bearing failure" not in caplog.text


def test_intent_metadata_and_tag_are_attached():
    config = {"configurable": {"thread_id": "conversation-7"}}
    result = build_langfuse_handler.trace_config(config, "product_consultation")
    assert result["metadata"]["intent"] == "product_consultation"
    assert "intent:product_consultation" in result["metadata"]["langfuse_tags"]
    assert result["metadata"]["langfuse_session_id"] == "conversation-7"


def test_graph_config_keeps_regular_execution_without_handler():
    config = {"configurable": {"thread_id": "conversation-7"}}
    result = graph_runtime_config(config, "other", {"langfuse_enabled": False})
    assert result == config


def test_graph_runtime_config_attaches_session_and_pending_intent_metadata(monkeypatch):
    handler = object()
    monkeypatch.setattr("app.observability.langfuse.build_langfuse_handler", lambda settings: handler)
    result = graph_runtime_config(
        {"configurable": {"thread_id": "session-9"}, "metadata": {"request_id": "r1"}, "callbacks": ["existing"]}, "pending", object()
    )
    assert result["metadata"]["langfuse_session_id"] == "session-9"
    assert result["metadata"]["intent"] == "pending"
    assert result["metadata"]["langfuse_tags"] == ["intent:pending"]
    assert result["metadata"]["request_id"] == "r1"
    assert result["callbacks"] == ["existing", handler]


def test_classification_updates_trace_intent(monkeypatch):
    from app.workflow import graph

    class Callback:
        updates = []

        def update_current_trace(self, **kwargs):
            self.updates.append(kwargs)

    callback = Callback()
    graph.update_trace_intent(
        callback, "refund_return", {"session_id": "session-3", "raw_message": "private"}
    )
    assert callback.updates == [{
        "session_id": "session-3",
        "metadata": {"intent": "refund_return"},
        "tags": ["intent:refund_return"],
    }]
    assert "private" not in repr(callback.updates)


def test_sdk_mask_is_installed_with_recursive_sanitizer(monkeypatch):
    captured = {}

    class FakeLangfuse:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            captured["client"] = self

    class FakeHandler:
        def __init__(self, **kwargs):
            pass

    monkeypatch.setitem(__import__("sys").modules, "langfuse", type("Module", (), {
        "Langfuse": FakeLangfuse,
        "get_client": staticmethod(lambda public_key: captured.get("client")),
    }))
    monkeypatch.setitem(
        __import__("sys").modules,
        "langfuse.langchain",
        type("Module", (), {"CallbackHandler": FakeHandler}),
    )
    from app.observability.langfuse import _create_callback

    _create_callback({"langfuse_public_key": "pk", "langfuse_secret_key": "sk", "langfuse_host": "http://local"})
    assert captured["mask"](data={"input": "call 13800138000"}) == {"input": "call [PHONE]"}
    assert captured["client"] is not None


def test_flush_failure_is_contained(monkeypatch, caplog):
    import sys
    from app.observability.langfuse import flush_langfuse

    monkeypatch.setitem(sys.modules, "langfuse", type("Module", (), {"get_client": staticmethod(lambda: type("Client", (), {"flush": lambda self: (_ for _ in ()).throw(RuntimeError("private"))})())}))
    with caplog.at_level(logging.WARNING):
        flush_langfuse()
    assert "private" not in caplog.text
