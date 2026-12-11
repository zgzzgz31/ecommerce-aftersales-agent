"""A small, bounded ReAct loop used by workflow agent nodes."""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Literal

from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, ToolMessage

from app.workflow.state import AgentLimits
from app.workflow.tool_adapter import (
    TOOL_ERROR_MESSAGE,
    is_tool_error_message,
    sanitize_tool_result,
)

StopReason = Literal["answer", "limit", "repeat", "tool_error", "ticket_pending"]
AGENT_LIMIT_MESSAGE = "我暂时无法继续处理这次请求，请补充必要信息后重试。"
EMPTY_RESPONSE_MESSAGE = "我暂时无法生成有效回复，请补充信息后重试。"


@dataclass(frozen=True)
class AgentResult:
    answer: str
    messages: list[BaseMessage]
    steps: int
    tokens: int
    stop_reason: StopReason
    pending_tool_call: dict[str, Any] | None = None


async def _emit(on_event: Callable[..., Any] | None, name: str, **payload: Any) -> None:
    if on_event is None:
        return
    event = {"name": name, **payload}
    try:
        result = on_event(name, event)
    except TypeError:
        result = on_event(event)
    if inspect.isawaitable(result):
        await result


async def _emit_chunk(on_chunk: Callable[[str], Any] | None, content: str) -> None:
    if on_chunk is None or not content:
        return
    result = on_chunk(content)
    if inspect.isawaitable(result):
        await result


def _content_text(message: BaseMessage, *, strip: bool = True) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "".join(str(part.get("text", "")) if isinstance(part, dict) else str(part) for part in content)
    else:
        text = str(content) if content else ""
    return text.strip() if strip else text


def _response_tokens(response: BaseMessage) -> int:
    usage = getattr(response, "usage_metadata", None) or getattr(response, "response_metadata", {}).get("token_usage")
    if isinstance(usage, dict):
        for key in ("total_tokens", "total", "tokens"):
            value = usage.get(key)
            if isinstance(value, (int, float)):
                return max(0, int(value))
        values = [usage.get(key, 0) for key in ("input_tokens", "output_tokens", "prompt_tokens", "completion_tokens")]
        if any(isinstance(value, (int, float)) for value in values):
            return max(0, int(sum(value for value in values if isinstance(value, (int, float)))))
    return int(len(_content_text(response)) * 0.5)


def _call_key(tool_call: dict[str, Any]) -> str:
    name = str(tool_call.get("name", ""))
    args = tool_call.get("args", {})
    try:
        normalized = json.dumps(args, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)
    except (TypeError, ValueError):
        normalized = repr(args)
    return f"{name}:{normalized}"


async def run_bare_agent(
    messages: list[BaseMessage],
    model_with_tools: Any,
    executor: Any,
    limits: AgentLimits,
    on_event: Callable[..., Any] | None = None,
    on_chunk: Callable[[str], Any] | None = None,
    before_tool: Callable[[dict[str, Any]], Awaitable[bool] | bool] | None = None,
) -> AgentResult:
    """Run a bounded tool-calling loop, mutating ``messages`` in place."""

    working_messages = messages
    steps = 0
    tokens = 0
    seen_calls: set[str] = set()

    while steps < limits.max_steps and tokens < limits.max_tokens:
        await _emit(on_event, "model_call", step=steps + 1)
        if hasattr(model_with_tools, "astream"):
            response = None
            async for chunk in model_with_tools.astream(working_messages):
                if isinstance(chunk, AIMessageChunk):
                    response = chunk if response is None else response + chunk
                else:
                    response = chunk
                tool_data = bool(
                    getattr(chunk, "tool_call_chunks", None)
                    or getattr(chunk, "tool_calls", None)
                )
                if not tool_data:
                    # Whitespace is meaningful between incremental chunks:
                    # stripping each token destroyed paragraphs, lists and
                    # spaces inside product names before the browser saw them.
                    await _emit_chunk(on_chunk, _content_text(chunk, strip=False))
            if response is None:
                response = AIMessage(content="")
        else:
            response = await model_with_tools.ainvoke(working_messages)
            if not getattr(response, "tool_calls", None):
                await _emit_chunk(on_chunk, _content_text(response))
        steps += 1
        working_messages.append(response)
        tokens += _response_tokens(response)
        tool_calls = list(getattr(response, "tool_calls", None) or [])

        if not tool_calls:
            answer = _content_text(response)
            if answer:
                await _emit(on_event, "stop", reason="answer", step=steps)
                return AgentResult(answer, working_messages, steps, tokens, "answer")
            if steps >= limits.max_steps or tokens >= limits.max_tokens:
                await _emit(on_event, "stop", reason="limit", step=steps)
                return AgentResult(AGENT_LIMIT_MESSAGE, working_messages, steps, tokens, "limit")
            continue

        for tool_call in tool_calls:
            key = _call_key(tool_call)
            if key in seen_calls:
                await _emit(on_event, "stop", reason="repeat", step=steps)
                return AgentResult("我需要更多信息才能继续处理，请补充后重试。", working_messages, steps, tokens, "repeat")
            seen_calls.add(key)
            await _emit(
                on_event,
                "tool_call",
                step=steps,
                tool_name=str(tool_call.get("name", "")),
                tool_call=tool_call,
            )
            if before_tool is not None:
                should_pause = before_tool(tool_call)
                if inspect.isawaitable(should_pause):
                    should_pause = await should_pause
                if should_pause:
                    await _emit(on_event, "stop", reason="ticket_pending", step=steps)
                    return AgentResult(
                        "",
                        working_messages,
                        steps,
                        tokens,
                        "ticket_pending",
                        pending_tool_call=dict(tool_call),
                    )
            try:
                result = await executor.execute(tool_call)
                if not isinstance(result, ToolMessage):
                    result = ToolMessage(content=str(getattr(result, "content", result)), tool_call_id=str(tool_call.get("id", "")))
                result = sanitize_tool_result(result)
                if is_tool_error_message(result):
                    working_messages.append(result)
                    await _emit(
                        on_event,
                        "tool_result",
                        step=steps,
                        status="error",
                        tool_name=str(tool_call.get("name", "")),
                        result=result.content,
                    )
                    await _emit(on_event, "stop", reason="tool_error", step=steps)
                    return AgentResult(TOOL_ERROR_MESSAGE, working_messages, steps, tokens, "tool_error")
            except Exception:
                result = ToolMessage(content=TOOL_ERROR_MESSAGE, tool_call_id=str(tool_call.get("id", "")))
                working_messages.append(result)
                await _emit(
                    on_event,
                    "tool_result",
                    step=steps,
                    status="error",
                    tool_name=str(tool_call.get("name", "")),
                    result=result.content,
                )
                await _emit(on_event, "stop", reason="tool_error", step=steps)
                return AgentResult(TOOL_ERROR_MESSAGE, working_messages, steps, tokens, "tool_error")
            working_messages.append(result)
            tokens += int(len(_content_text(result)) * 0.5)
            await _emit(
                on_event,
                "tool_result",
                step=steps,
                status="ok",
                tool_name=str(tool_call.get("name", "")),
                result=result.content,
            )
            action_options = (result.additional_kwargs or {}).get("action_options")
            if action_options:
                await _emit(on_event, "action_options", items=action_options)
            if tokens >= limits.max_tokens:
                await _emit(on_event, "stop", reason="limit", step=steps)
                return AgentResult(AGENT_LIMIT_MESSAGE, working_messages, steps, tokens, "limit")

    await _emit(on_event, "stop", reason="limit", step=steps)
    return AgentResult(AGENT_LIMIT_MESSAGE, working_messages, steps, tokens, "limit")


__all__ = ["AGENT_LIMIT_MESSAGE", "AgentResult", "run_bare_agent"]
