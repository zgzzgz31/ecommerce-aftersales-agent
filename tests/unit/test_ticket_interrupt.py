from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command

from app.workflow.agent_loop import AgentResult
from app.workflow.graph import build_workflow_graph
from app.workflow.nodes import WorkflowDependencies
from app.workflow.state import create_initial_state


def _deps(confirm_runner, runner):
    class Classifier:
        async def classify(self, _message):
            return SimpleNamespace(intent="order", confidence=1.0)

    return WorkflowDependencies(
        classifier=Classifier(),
        retrieval_service_factory=lambda: None,
        agent_runner=runner,
        low_confidence_repository=None,
        model=None,
        event_logger=None,
        ticket_confirmation_runner=confirm_runner,
    )


@pytest.mark.asyncio
async def test_ticket_preview_interrupt_does_not_execute_confirmation_runner():
    calls = []

    async def runner(*, state, model):
        call = {"name": "create_ticket", "id": call_id, "args": {"description": "broken", "ticket_type": "complaint"}}
        return AgentResult("", [*state["messages"], AIMessage(content="", tool_calls=[call])], 1, 1, "ticket_pending", call)

    async def confirm_runner(**kwargs):
        calls.append(kwargs)
        return ToolMessage(content="created", tool_call_id=call_id)

    graph = build_workflow_graph(_deps(confirm_runner, runner), MemorySaver())
    state = create_initial_state(session_id="ticket-unit", conversation_id=7, raw_message="make ticket, ticket_type: complaint, description: broken")
    state["messages"] = [HumanMessage(content="make ticket")]
    config = {"configurable": {"thread_id": "ticket-unit"}}
    events = [event async for event in graph.astream(state, config=config, stream_mode=["updates"], version="v2")]
    call_id = (await graph.aget_state(config)).values["pending_tool_call_id"]

    interrupt = next(event["data"]["__interrupt__"][0] for event in events if "__interrupt__" in event["data"])
    assert interrupt.value["kind"] == "ticket_preview"
    saved = (await graph.aget_state(config)).values
    assert saved["pending_ticket"]["tool_call_id"] == call_id
    assert saved["pending_ticket"]["args"] == {"ticket_type": "complaint", "description": "broken"}
    assert calls == []


@pytest.mark.asyncio
async def test_ticket_confirmation_resume_uses_same_thread_and_runner_once():
    confirmations = []

    async def runner(*, state, model):
        if state.get("ticket_decision") == "confirm":
            return AgentResult("done", [*state.get("messages", []), AIMessage(content="done")], 1, 1, "answer")
        call = {"name": "create_ticket", "id": call_id, "args": {"description": "broken", "ticket_type": "complaint"}}
        return AgentResult("", [*state["messages"], AIMessage(content="", tool_calls=[call])], 1, 1, "ticket_pending", call)

    async def confirm_runner(**kwargs):
        confirmations.append(kwargs["confirmation"])
        return ToolMessage(content="ticket TK1", tool_call_id=call_id)

    graph = build_workflow_graph(_deps(confirm_runner, runner), MemorySaver())
    state = create_initial_state(session_id="ticket-resume", conversation_id=8, raw_message="make ticket, ticket_type: complaint, description: broken")
    state["messages"] = [HumanMessage(content="make ticket")]
    config = {"configurable": {"thread_id": "ticket-resume"}}
    _ = [event async for event in graph.astream(state, config=config, stream_mode=["updates"], version="v2")]
    call_id = (await graph.aget_state(config)).values["pending_tool_call_id"]
    resumed = [event async for event in graph.astream(Command(resume={"decision": "confirm", "tool_call_id": call_id}), config=config, stream_mode=["updates", "custom"], version="v2")]

    assert confirmations == [{"decision": "confirm", "tool_call_id": call_id}]
    saved = (await graph.aget_state(config)).values
    assert saved["ticket_decision"] == "confirm"
    model_context = saved["model_context_messages"]
    ai_index = next(
        index
        for index, message in enumerate(model_context)
        if isinstance(message, AIMessage)
        and any(call.get("id") == call_id for call in message.tool_calls)
    )
    assert isinstance(model_context[ai_index + 1], ToolMessage)
    assert model_context[ai_index + 1].tool_call_id == call_id
    custom_events = [event["data"] for event in resumed if event["type"] == "custom"]
    assert {"kind": "tool_result", "tool": "create_ticket", "result": "ticket TK1"} in custom_events
    assert any("log_event" in event["data"] for event in resumed)


@pytest.mark.asyncio
async def test_ticket_confirmation_resume_emits_tool_result_event():
    async def runner(*, state, model):
        call = {"name": "create_ticket", "id": call_id, "args": {"description": "broken", "ticket_type": "complaint"}}
        return AgentResult("", [*state["messages"], AIMessage(content="", tool_calls=[call])], 1, 1, "ticket_pending", call)

    async def confirm_runner(**kwargs):
        return ToolMessage(content="ticket TK2", tool_call_id=call_id)

    graph = build_workflow_graph(_deps(confirm_runner, runner), MemorySaver())
    state = create_initial_state(session_id="ticket-event", conversation_id=11, raw_message="make ticket, ticket_type: complaint, description: broken")
    state["messages"] = [HumanMessage(content="make ticket")]
    config = {"configurable": {"thread_id": "ticket-event"}}
    _ = [event async for event in graph.astream(state, config=config, stream_mode=["updates", "custom"], version="v2")]
    call_id = (await graph.aget_state(config)).values["pending_tool_call_id"]
    resumed = [event async for event in graph.astream(Command(resume={"decision": "confirm", "tool_call_id": call_id}), config=config, stream_mode=["updates", "custom"], version="v2")]

    custom = [event["data"] for event in resumed if event.get("type") == "custom"]
    assert {"kind": "tool_result", "tool": "create_ticket", "result": "ticket TK2"} in custom


@pytest.mark.asyncio
async def test_invalid_ticket_resume_does_not_cancel_or_call_runner():
    calls = []

    async def runner(*, state, model):
        call = {"name": "create_ticket", "id": call_id, "args": {"description": "x", "ticket_type": "complaint"}}
        return AgentResult("", [*state["messages"], AIMessage(content="", tool_calls=[call])], 1, 1, "ticket_pending", call)

    async def confirm_runner(**kwargs):
        calls.append(kwargs)
        return ToolMessage(content="should not run", tool_call_id=call_id)

    graph = build_workflow_graph(_deps(confirm_runner, runner), MemorySaver())
    state = create_initial_state(session_id="ticket-invalid", conversation_id=10, raw_message="make ticket, ticket_type: complaint, description: broken")
    state["messages"] = [HumanMessage(content="make ticket")]
    config = {"configurable": {"thread_id": "ticket-invalid"}}
    _ = [event async for event in graph.astream(state, config=config, stream_mode=["updates"], version="v2")]
    call_id = (await graph.aget_state(config)).values["pending_tool_call_id"]

    with pytest.raises(ValueError, match="does not match"):
        _ = [event async for event in graph.astream(Command(resume={"decision": "cancel", "tool_call_id": "wrong"}), config=config, stream_mode=["updates"], version="v2")]
    saved = (await graph.aget_state(config)).values
    assert saved["pending_tool_call_id"] == call_id
    assert saved["pending_ticket"] is not None
    assert calls == []
