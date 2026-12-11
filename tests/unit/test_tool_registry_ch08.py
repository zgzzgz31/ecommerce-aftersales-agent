import pytest

from app.tools.registry import ToolRegistry
from app.tools.setup import setup_tools
from app.tools.spec import ToolSpec


def test_builtin_specs_include_metadata_and_exclude_logistics():
    from app.tools.registry import tool_registry

    tool_registry.clear()
    setup_tools()
    names = {spec.name for spec in tool_registry.snapshot()}
    assert names == {"query_order", "query_product", "query_faq", "create_ticket", "submit_return_application"}
    assert tool_registry.get_spec("create_ticket").access == "write"
    assert tool_registry.get_spec("query_order").parameters_schema["required"] == ["order_id"]


def test_source_refresh_removes_only_old_mcp_tools():
    registry = ToolRegistry()
    registry.register(ToolSpec("query_order", "order", {}, "builtin", None, "read", object()))
    registry.register(ToolSpec("track", "track", {}, "mcp", "logistics", "read", object()))
    registry.unregister_source("mcp", "logistics")
    assert registry.get_spec("query_order") is not None
    assert registry.get_spec("track") is None


def test_duplicate_names_require_explicit_source_replacement():
    registry = ToolRegistry()
    first = ToolSpec("same", "first", {}, "mcp", "one", "read", object())
    second = ToolSpec("same", "second", {}, "mcp", "two", "read", object())
    registry.register(first)
    with pytest.raises(ValueError):
        registry.register(second)


def test_local_access_policy_has_known_and_unknown_decisions():
    from app.tools.policy import local_access_for

    assert local_access_for("query_order") == "read"
    assert local_access_for("create_ticket") == "write"
    assert local_access_for("missing") is None
