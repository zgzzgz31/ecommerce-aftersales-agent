"""Deterministic ch05 acceptance coverage using the workflow integration fakes."""

import pytest
import pytest_asyncio
from langchain_core.messages import AIMessage

from app.knowledge.generation_control import KNOWLEDGE_REFUSAL
from tests.integration.test_workflow_chat import FakeModel, FakeRetrieval, build_service


@pytest_asyncio.fixture(autouse=True)
async def close_acceptance_services():
    yield
    import tests.integration.test_workflow_chat as workflow_chat

    while workflow_chat._ACTIVE_SERVICES:
        service = workflow_chat._ACTIVE_SERVICES.pop()
        await service.aclose()


@pytest.mark.asyncio
async def test_policy_forces_retrieval_before_agent(monkeypatch, tmp_path):
    service, retrieval, _ = build_service(
        monkeypatch,
        intents={"邮费": "product_consultation"},
        checkpoint_path=tmp_path / "policy.db",
    )
    events = [event async for event in service.stream_chat("accept-policy", "邮费", object())]
    stages = [event["stage"] for event in events if event["type"] == "workflow_stage"]

    assert retrieval.queries == ["邮费"]
    assert stages.index("knowledge_retrieval") < stages.index("confidence_gate")
    assert "citations" in [event["type"] for event in events]


@pytest.mark.asyncio
async def test_business_order_logistics_uses_agent_tools(monkeypatch, tmp_path):
    model = FakeModel(
        tool_sequences={
            "订单1001物流到哪了": [
                AIMessage(content="", tool_calls=[{"name": "query_order", "args": {"order_id": "1001"}, "id": "a1"}]),
                AIMessage(content="", tool_calls=[{"name": "query_logistics", "args": {"order_id": "1001"}, "id": "a2"}]),
                AIMessage(content="包裹正在运输中。"),
            ]
        }
    )
    service, retrieval, _ = build_service(
        monkeypatch,
        model=model,
        intents={"订单1001物流到哪了": "logistics"},
        checkpoint_path=tmp_path / "order.db",
    )
    events = [event async for event in service.stream_chat("accept-order", "订单1001物流到哪了", object())]

    assert retrieval.queries == []
    assert [event["tool"] for event in events if event["type"] == "tool_call"] == [
        "query_order",
        "query_logistics",
    ]
    assert any(event["type"] == "chunk" for event in events)


@pytest.mark.asyncio
async def test_complaint_has_two_independent_actions(monkeypatch, tmp_path):
    service, _, model = build_service(
        monkeypatch,
        intents={"我要投诉": "complaint"},
        checkpoint_path=tmp_path / "complaint.db",
    )
    events = [event async for event in service.stream_chat("accept-complaint", "我要投诉", object())]

    assert model.calls == []
    options = next(event for event in events if event["type"] == "action_options")["items"]
    assert {item["id"] for item in options} == {"handoff", "create_ticket"}


@pytest.mark.asyncio
async def test_chitchat_is_fixed_without_model_call(monkeypatch, tmp_path):
    service, _, model = build_service(
        monkeypatch,
        intents={"你好": "chitchat"},
        checkpoint_path=tmp_path / "chitchat.db",
    )
    events = [event async for event in service.stream_chat("accept-chitchat", "你好", object())]

    assert model.calls == []
    assert "您好！我是小阳智能客服，很高兴为您服务。" in "".join(
        event.get("content", "") for event in events if event["type"] == "chunk"
    )


@pytest.mark.asyncio
async def test_low_confidence_refuses_and_checkpoint_is_reusable(monkeypatch, tmp_path):
    service, _, model = build_service(
        monkeypatch,
        intents={"未知问题": "product_consultation"},
        checkpoint_path=tmp_path / "restart.db",
    )
    from app.knowledge.schemas import KnowledgeToolResult

    service._retrieval_factory = lambda _db: FakeRetrieval(
        KnowledgeToolResult(status="low_confidence", canonical_query="未知问题", reason="no_candidates")
    )
    first = [event async for event in service.stream_chat("accept-restart", "未知问题", object())]
    assert "agent_node" not in [event.get("stage") for event in first if event["type"] == "workflow_stage"]
    assert "".join(event.get("content", "") for event in first if event["type"] == "chunk") == KNOWLEDGE_REFUSAL
    assert model.calls == []
    import tests.integration.test_workflow_chat as workflow_chat

    await service.aclose()
    if service in workflow_chat._ACTIVE_SERVICES:
        workflow_chat._ACTIVE_SERVICES.remove(service)

    service2, _, model2 = build_service(
        monkeypatch,
        intents={"未知问题": "product_consultation"},
        retrieval=FakeRetrieval(
            KnowledgeToolResult(
                status="low_confidence",
                canonical_query="未知问题",
                reason="no_candidates",
            )
        ),
        checkpoint_path=tmp_path / "restart.db",
    )
    second = [event async for event in service2.stream_chat("accept-restart", "未知问题", object())]
    assert second[-1]["type"] == "done"
    assert (tmp_path / "restart.db").is_file()
    assert "confidence_gate" in [
        event["stage"] for event in second if event["type"] == "workflow_stage"
    ]
    assert model2.calls == []
