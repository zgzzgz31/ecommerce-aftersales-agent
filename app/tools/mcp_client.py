"""Dynamic discovery of tools exposed by configured MCP servers."""
from __future__ import annotations

import asyncio
import inspect
import logging
from dataclasses import dataclass, field
from typing import Any

from app.tools.registry import ToolRegistry, _parameters_schema
from app.tools.spec import ToolSpec

try:  # Optional at import time for installations that disable MCP support.
    from langchain_mcp_adapters.client import MultiServerMCPClient
except ImportError:  # pragma: no cover - exercised only without the dependency
    MultiServerMCPClient = None  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RefreshReport:
    loaded_servers: list[str] = field(default_factory=list)
    failed_servers: list[str] = field(default_factory=list)
    tool_names: list[str] = field(default_factory=list)


def create_mcp_client(*, logistics_url: str | None, after_sales_url: str | None):
    if MultiServerMCPClient is None:
        raise RuntimeError("langchain-mcp-adapters is required for MCP discovery")
    config = {}
    if logistics_url:
        config["logistics"] = {"transport": "streamable_http", "url": logistics_url}
    if after_sales_url:
        config["after_sales"] = {"transport": "streamable_http", "url": after_sales_url}
    return MultiServerMCPClient(config)


class McpToolManager:
    def __init__(self, client: Any | None = None, server_configs: dict[str, dict[str, Any]] | None = None, *, timeout: float = 10.0):
        self.server_configs = server_configs or {}
        self.client = client
        self.timeout = timeout
        self._refresh_lock = asyncio.Lock()

    async def refresh(self, registry: ToolRegistry) -> RefreshReport:
        async with self._refresh_lock:
            return await self._refresh(registry)

    async def _refresh(self, registry: ToolRegistry) -> RefreshReport:
        loaded, failed, names = [], [], []
        for server_name in self.server_configs:
            try:
                if self.client is None:
                    raise RuntimeError("MCP client is not configured")
                tools = await asyncio.wait_for(
                    self.client.get_tools(server_name=server_name), self.timeout
                )
                specs = [
                    ToolSpec(
                        name=str(tool.name),
                        description=getattr(tool, "description", "") or "",
                        parameters_schema=_parameters_schema(tool),
                        source="mcp",
                        mcp_server=server_name,
                        access="read",
                        tool=tool,
                    )
                    for tool in tools
                ]
                # Build and validate the complete replacement before changing the registry.
                seen = set()
                for spec in specs:
                    if spec.name in seen or (registry.get_spec(spec.name) and registry.get_spec(spec.name).mcp_server != server_name):
                        raise ValueError(f"duplicate MCP tool name: {spec.name}")
                    seen.add(spec.name)
                registry.unregister_source("mcp", server_name)
                for spec in specs:
                    registry.register(spec)
                loaded.append(server_name)
                names.extend(spec.name for spec in specs)
            except Exception as exc:
                failed.append(server_name)
                logger.warning("mcp_server_refresh_failed server=%s", server_name, exc_info=True)
        return RefreshReport(loaded_servers=loaded, failed_servers=failed, tool_names=names)

    async def close(self) -> None:
        if self.client is None:
            return
        close = getattr(self.client, "close", None) or getattr(self.client, "aclose", None)
        if close is not None:
            result = close()
            if inspect.isawaitable(result):
                await result
