from __future__ import annotations

from types import SimpleNamespace

import pytest

from app.tools.registry import ToolRegistry


class FakeMultiServerClient:
    def __init__(self, tools):
        self.tools = tools
        self.closed = False

    async def get_tools(self, *, server_name):
        value = self.tools[server_name]
        if isinstance(value, Exception):
            raise value
        return value

    async def close(self):
        self.closed = True


def fake_tool(name):
    return SimpleNamespace(
        name=name,
        description=f"Description for {name}",
        args_schema=None,
        tool_call_schema=None,
    )


def test_mcp_tool_dict_schema_is_registered_as_json_schema():
    from app.tools.registry import _parameters_schema

    tool = SimpleNamespace(
        name="query_logistics",
        description="query logistics",
        args_schema={
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
        tool_call_schema={
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
    )

    assert _parameters_schema(tool) == {
        "type": "object",
        "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"],
    }


@pytest.mark.asyncio
async def test_refresh_registers_mcp_tools_and_replaces_server_snapshot():
    from app.tools.mcp_client import McpToolManager

    fake_client = FakeMultiServerClient({"logistics": [fake_tool("query_logistics")]})
    manager = McpToolManager(client=fake_client, server_configs={"logistics": {}})
    registry = ToolRegistry()

    report = await manager.refresh(registry)
    assert report.tool_names == ["query_logistics"]
    assert report.loaded_servers == ["logistics"]
    assert registry.get_spec("query_logistics").source == "mcp"
    assert registry.get_spec("query_logistics").access == "read"
    assert registry.get_spec("query_logistics").mcp_server == "logistics"

    fake_client.tools["logistics"] = [fake_tool("query_route")]
    await manager.refresh(registry)
    assert registry.get_spec("query_logistics") is None
    assert registry.get_spec("query_route") is not None


@pytest.mark.asyncio
async def test_refresh_keeps_failed_server_snapshot_and_refreshes_other_servers():
    from app.tools.mcp_client import McpToolManager

    fake_client = FakeMultiServerClient(
        {"logistics": [fake_tool("query_logistics")], "after_sales": [fake_tool("query_refund")]}
    )
    manager = McpToolManager(
        client=fake_client,
        server_configs={"logistics": {}, "after_sales": {}},
    )
    registry = ToolRegistry()
    await manager.refresh(registry)

    fake_client.tools["logistics"] = RuntimeError("offline")
    fake_client.tools["after_sales"] = [fake_tool("query_return")]
    report = await manager.refresh(registry)

    assert report.failed_servers == ["logistics"]
    assert registry.get_spec("query_logistics") is not None
    assert registry.get_spec("query_refund") is None
    assert registry.get_spec("query_return") is not None


@pytest.mark.asyncio
async def test_close_closes_client_resources_when_supported():
    from app.tools.mcp_client import McpToolManager

    client = FakeMultiServerClient({})
    manager = McpToolManager(client=client, server_configs={})
    await manager.close()
    assert client.closed


def test_client_uses_official_streamable_http_configuration(monkeypatch):
    import app.tools.mcp_client as mcp_module

    captured = {}

    class FakeClient:
        def __init__(self, config):
            captured.update(config)

    monkeypatch.setattr(mcp_module, "MultiServerMCPClient", FakeClient)
    client = mcp_module.create_mcp_client(
        logistics_url="http://logistics/mcp",
        after_sales_url="http://after-sales/mcp",
    )

    assert isinstance(client, FakeClient)
    assert captured["logistics"] == {
        "transport": "streamable_http",
        "url": "http://logistics/mcp",
    }
    assert captured["after_sales"] == {
        "transport": "streamable_http",
        "url": "http://after-sales/mcp",
    }
