"""Adapters for using the existing tool service from the bare agent loop."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from langchain_core.messages import ToolMessage

if TYPE_CHECKING:
    from app.services.tool_executor import ToolExecutor

TOOL_ERROR_MESSAGE = "工具暂时无法完成请求，请稍后重试。"
CREATE_TICKET_CONFIRMATION_MESSAGE = "请先确认建工单或转人工，再执行对应操作。"
CREATE_TICKET_ACTION_OPTIONS = [
    {"id": "handoff", "label": "转人工", "kind": "frontend_simulation"},
    {"id": "create_ticket", "label": "建工单", "kind": "tool_confirmation"},
]
_TOOL_FAILURE_PREFIX = "工具执行失败:"


def is_tool_error_message(message: ToolMessage) -> bool:
    """Identify the existing executor's exception-bearing result contract."""

    content = message.content if isinstance(message.content, str) else str(message.content)
    execution = (message.additional_kwargs or {}).get("tool_execution") or {}
    return content.startswith(_TOOL_FAILURE_PREFIX) or bool(
        (message.additional_kwargs or {}).get("agent_tool_error")
    ) or execution.get("status") in {"失败", "超时", "校验拦下"}


def sanitize_tool_result(message: ToolMessage) -> ToolMessage:
    """Replace exception-bearing executor output with a safe, marked result."""

    if not is_tool_error_message(message):
        return message
    return ToolMessage(
        content=TOOL_ERROR_MESSAGE,
        tool_call_id=message.tool_call_id,
        additional_kwargs={"agent_tool_error": True, **(message.additional_kwargs or {})},
    )


class ToolExecutorAdapter:
    """Bind a ``ToolExecutor`` to the current conversation context.

    The agent loop deliberately knows only about ``execute(tool_call)``.  The
    existing service remains responsible for registry lookup, database
    injection, retries, timeouts, and persistence.
    """

    def __init__(self, executor: "ToolExecutor", conversation_id: int) -> None:
        self.executor = executor
        self.conversation_id = conversation_id

    async def execute(
        self, tool_call: dict[str, Any], confirmation: dict[str, Any] | None = None
    ) -> ToolMessage:
        if confirmation is None:
            # Keep compatibility with request-scoped executors supplied by
            # older workflow tests and integrations.
            result = await self.executor.execute_tool_call(tool_call, self.conversation_id)
        else:
            result = await self.executor.execute_tool_call(
                tool_call, self.conversation_id, confirmation=confirmation
            )
        if str(tool_call.get("name", "")) == "create_ticket" and confirmation is None:
            register_pending = getattr(self.executor, "register_pending_confirmation", None)
            if register_pending is not None:
                register_pending(self.conversation_id, str(tool_call.get("id", "")))
            kwargs = dict(result.additional_kwargs or {})
            kwargs["action_options"] = CREATE_TICKET_ACTION_OPTIONS
            # Preserve the executor's permission-denied content and audit
            # metadata while exposing the existing Chapter 6 action buttons.
            result = ToolMessage(
                content=result.content or CREATE_TICKET_CONFIRMATION_MESSAGE,
                tool_call_id=result.tool_call_id,
                additional_kwargs=kwargs,
            )
        return sanitize_tool_result(result)


def adapt_tool_executor(executor: "ToolExecutor", conversation_id: int) -> ToolExecutorAdapter:
    """Create the loop-facing adapter for a request-scoped executor."""

    return ToolExecutorAdapter(executor, conversation_id)


__all__ = [
    "TOOL_ERROR_MESSAGE",
    "CREATE_TICKET_CONFIRMATION_MESSAGE",
    "CREATE_TICKET_ACTION_OPTIONS",
    "ToolExecutorAdapter",
    "adapt_tool_executor",
    "is_tool_error_message",
    "sanitize_tool_result",
]
