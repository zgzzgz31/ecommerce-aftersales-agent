"""Deterministic contract tests for the bounded bare agent loop."""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.workflow.agent_loop import AGENT_LIMIT_MESSAGE, TOOL_ERROR_MESSAGE, run_bare_agent
from app.workflow.state import AgentLimits
from app.workflow.tool_adapter import ToolExecutorAdapter


class FakeModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0

    async def ainvoke(self, _messages):
        self.calls += 1
        return self.responses.pop(0)


class FakeExecutor:
    def __init__(self, results=None, error=None):
        self.results = list(results or [])
        self.error = error
        self.calls = []

    async def execute(self, tool_call):
        self.calls.append(tool_call)
        if self.error:
            raise self.error
        return self.results.pop(0)


def ai(content="", calls=None, tokens=None):
    message = AIMessage(content=content, tool_calls=calls or [])
    if tokens is not None:
        message.usage_metadata = {"total_tokens": tokens}
    return message


def call(name="lookup", args=None, call_id="call-1"):
    return {"name": name, "args": args or {"q": "x"}, "id": call_id, "type": "tool_call"}


@pytest.mark.asyncio
async def test_immediate_answer_and_events():
    events = []
    model = FakeModel([ai("done", tokens=4)])
    result = await run_bare_agent([HumanMessage(content="hi")], model, FakeExecutor(), AgentLimits(4, 100), lambda name, *_: events.append(name))
    assert (result.answer, result.steps, result.tokens, result.stop_reason) == ("done", 1, 4, "answer")
    assert events == ["model_call", "stop"]
    assert model.calls == 1


@pytest.mark.asyncio
async def test_stream_preserves_whitespace_chunks_so_lists_and_words_stay_intact():
    from langchain_core.messages import AIMessageChunk
    class StreamingModel:
        async def astream(self, messages):
            for content in ['结论：', '**1年**', '\n\n', '- ', '保留凭证', '\n', '- ', '仅适用电子产品', ' ', '[1]']:
                yield AIMessageChunk(content=content)
    chunks = []
    result = await run_bare_agent([], StreamingModel(), FakeExecutor(), AgentLimits(4,100), on_chunk=chunks.append)
    expected = '结论：**1年**\n\n- 保留凭证\n- 仅适用电子产品 [1]'
    assert ''.join(chunks) == expected
    assert result.answer == expected


@pytest.mark.asyncio
async def test_one_tool_then_answer():
    tc = call()
    model = FakeModel([ai(calls=[tc], tokens=2), ai("answer", tokens=3)])
    executor = FakeExecutor([ToolMessage(content="value", tool_call_id="call-1")])
    result = await run_bare_agent([], model, executor, AgentLimits(4, 100))
    assert result.stop_reason == "answer"
    assert result.steps == 2
    assert [m.type for m in result.messages] == ["ai", "tool", "ai"]
    assert model.calls == 2


@pytest.mark.asyncio
async def test_two_sequential_tools():
    first, second = call("one", {"a": 1}, "1"), call("two", {"b": 2}, "2")
    model = FakeModel([ai(calls=[first], tokens=1), ai(calls=[second], tokens=1), ai("final", tokens=1)])
    executor = FakeExecutor([ToolMessage(content="one-result", tool_call_id="1"), ToolMessage(content="two-result", tool_call_id="2")])
    result = await run_bare_agent([], model, executor, AgentLimits(4, 100))
    assert result.stop_reason == "answer" and result.steps == 3
    assert [m.content for m in result.messages if isinstance(m, ToolMessage)] == ["one-result", "two-result"]


@pytest.mark.asyncio
async def test_repeated_identical_call_stops_without_another_model_call():
    tc = call(args={"b": 2, "a": 1})
    duplicate = call(args={"a": 1, "b": 2}, call_id="different")
    model = FakeModel([ai(calls=[tc]), ai(calls=[duplicate]), ai("must not run")])
    executor = FakeExecutor([ToolMessage(content="value", tool_call_id="call-1")])
    result = await run_bare_agent([], model, executor, AgentLimits(4, 100))
    assert result.stop_reason == "repeat" and result.steps == 2
    assert model.calls == 2
    assert len(executor.calls) == 1


@pytest.mark.asyncio
async def test_step_limit_prevents_extra_model_call():
    model = FakeModel([ai(calls=[call("loop")]), ai(calls=[call("loop2")]), ai("must not run")])
    executor = FakeExecutor([ToolMessage(content="x", tool_call_id="call-1"), ToolMessage(content="y", tool_call_id="call-1")])
    result = await run_bare_agent([], model, executor, AgentLimits(2, 100))
    assert result.stop_reason == "limit" and result.steps == 2 and result.answer == AGENT_LIMIT_MESSAGE
    assert model.calls == 2


@pytest.mark.asyncio
async def test_token_limit_prevents_extra_model_call():
    model = FakeModel([ai(calls=[call()], tokens=10), ai("must not run", tokens=1)])
    executor = FakeExecutor([ToolMessage(content="x", tool_call_id="call-1")])
    result = await run_bare_agent([], model, executor, AgentLimits(4, 10))
    assert result.stop_reason == "limit" and result.steps == 1
    assert model.calls == 1


@pytest.mark.asyncio
async def test_tool_exception_is_safe_and_terminal():
    model = FakeModel([ai(calls=[call()])])
    result = await run_bare_agent([], model, FakeExecutor(error=RuntimeError("secret credential")), AgentLimits(4, 100))
    assert result.stop_reason == "tool_error"
    assert result.messages[-1].content == "工具暂时无法完成请求，请稍后重试。"
    assert "secret" not in result.answer


@pytest.mark.asyncio
async def test_executor_error_tool_message_is_sanitized_and_terminal():
    model = FakeModel([ai(calls=[call()])])
    executor = FakeExecutor([ToolMessage(content="工具执行失败: secret credential", tool_call_id="call-1")])
    events = []
    result = await run_bare_agent([], model, executor, AgentLimits(4, 100), lambda name, *_: events.append(name))
    assert result.stop_reason == "tool_error"
    assert result.answer == TOOL_ERROR_MESSAGE
    assert result.messages[-1].content == TOOL_ERROR_MESSAGE
    assert all("secret credential" not in str(message) for message in result.messages)
    assert events[-2:] == ["tool_result", "stop"]


@pytest.mark.asyncio
async def test_tool_call_without_usage_uses_content_only_for_token_estimate():
    response = ai(calls=[call(name="very-long-tool-name", args={"secret": "x" * 100})])
    model = FakeModel([response])
    executor = FakeExecutor([ToolMessage(content="ok", tool_call_id="call-1")])
    result = await run_bare_agent([], model, executor, AgentLimits(4, 1))
    assert result.stop_reason == "limit"
    assert result.tokens == 1
    assert model.calls == 1


@pytest.mark.asyncio
async def test_agent_create_ticket_call_routes_through_executor_and_returns_action_options():
    class Executor:
        def __init__(self):
            self.calls = []

        async def execute_tool_call(self, tool_call, conversation_id):
            self.calls.append((tool_call, conversation_id))
            return ToolMessage(
                content="该操作需要明确确认后才能执行，请确认后重试。",
                tool_call_id=tool_call["id"],
                additional_kwargs={"tool_execution": {"status": "权限拒绝"}},
            )

    executor = Executor()
    adapter = ToolExecutorAdapter(executor, conversation_id=7)
    result = await adapter.execute(call("create_ticket", {"description": "bad"}))

    assert len(executor.calls) == 1
    assert "确认" in result.content
    assert {item["id"] for item in result.additional_kwargs["action_options"]} == {
        "handoff",
        "create_ticket",
    }
