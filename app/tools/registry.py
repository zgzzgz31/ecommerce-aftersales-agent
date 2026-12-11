"""Metadata-driven tool registry with source-aware refresh semantics."""
from __future__ import annotations
from typing import Any
from app.tools.policy import local_access_for
from app.tools.spec import ToolSpec

class ToolRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec | Any, *, replace_source: bool = False) -> None:
        if not isinstance(spec, ToolSpec):
            if not hasattr(spec, "name"):
                raise ValueError("tool must have a name")
            name = str(spec.name)
            spec = ToolSpec(name, getattr(spec, "description", "") or "", _parameters_schema(spec), "builtin", None, local_access_for(name) or "read", spec)
        existing = self._specs.get(spec.name)
        if existing is not None:
            same_source = existing.source == spec.source and existing.mcp_server == spec.mcp_server
            if not (replace_source and same_source):
                raise ValueError(f"tool '{spec.name}' is already registered from {existing.source}/{existing.mcp_server}")
        self._specs[spec.name] = spec

    def unregister_source(self, source: str, mcp_server: str | None) -> None:
        for name, spec in list(self._specs.items()):
            if spec.source == source and spec.mcp_server == mcp_server:
                del self._specs[name]

    def get_spec(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def snapshot(self) -> tuple[ToolSpec, ...]:
        return tuple(self._specs.values())

    def get_all_tools(self) -> list[Any]:
        return [spec.tool for spec in self._specs.values()]

    def get_tool_by_name(self, name: str) -> Any | None:
        spec = self._specs.get(name)
        return spec.tool if spec else None

    def unregister(self, name: str) -> bool:
        return self._specs.pop(name, None) is not None

    def clear(self) -> None:
        self._specs.clear()

    def __len__(self) -> int:
        return len(self._specs)

    def __contains__(self, name: str) -> bool:
        return name in self._specs

def _parameters_schema(tool: Any) -> dict[str, Any]:
    schema: Any = None
    args_schema = getattr(tool, "args_schema", None)
    if isinstance(args_schema, dict):
        schema = args_schema
    elif args_schema is not None and hasattr(args_schema, "model_json_schema"):
        try:
            schema = args_schema.model_json_schema()
        except Exception:
            schema = _fallback_schema(args_schema)
    elif args_schema is not None and hasattr(args_schema, "schema"):
        try:
            schema = args_schema.schema()
        except Exception:
            schema = _fallback_schema(args_schema)
    elif isinstance(getattr(tool, "tool_call_schema", None), dict):
        schema = tool.tool_call_schema
    elif hasattr(tool, "tool_call_schema"):
        call_schema = tool.tool_call_schema
        if hasattr(call_schema, "model_json_schema"):
            schema = call_schema.model_json_schema()
    if not isinstance(schema, dict):
        return {}
    schema = dict(schema)
    properties = dict(schema.get("properties") or {})
    required = list(schema.get("required") or [])
    for injected in ("db", "conversation_id"):
        properties.pop(injected, None)
        required = [item for item in required if item != injected]
    schema["properties"] = properties
    if required:
        schema["required"] = required
    else:
        schema.pop("required", None)
    schema.pop("$defs", None)
    schema.pop("definitions", None)
    return schema

def _fallback_schema(args_schema: Any) -> dict[str, Any]:
    fields = getattr(args_schema, "model_fields", {})
    properties: dict[str, Any] = {}
    required: list[str] = []
    for name, field in fields.items():
        annotation = getattr(field, "annotation", str)
        properties[name] = {"type": {int:'integer',bool:'boolean',float:'number',dict:'object',list:'array'}.get(annotation,'string')}
        if getattr(field, "is_required", lambda: True)():
            required.append(name)
    return {"type": "object", "properties": properties, "required": required}

tool_registry = ToolRegistry()
