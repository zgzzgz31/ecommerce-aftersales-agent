"""Metadata describing a tool exposed to a model."""
from dataclasses import dataclass
from typing import Any, Literal

@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters_schema: dict[str, Any]
    source: str
    mcp_server: str | None
    access: Literal["read", "write"]
    tool: Any
