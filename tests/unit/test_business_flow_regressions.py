from types import SimpleNamespace

import pytest
from langchain_core.messages import HumanMessage

from app.workflow import nodes
from app.workflow.intent import route_intent
from app.workflow.state import create_initial_state


@pytest.mark.asyncio
async def test_refund_reuses_numeric_order_from_latest_user_turn():
    state = create_initial_state(session_id="refund-number", conversation_id=1, raw_message="这个能退么？")
    state["history_context_messages"] = [HumanMessage(content="查订单ORD002"), HumanMessage(content="帮我查一下订单1001的状态")]
    result = await nodes.refund_order_slot(state, None)
    assert result["selected_order_id"] == "1001"


@pytest.mark.asyncio
async def test_current_order_beats_previous_selection():
    state = create_initial_state(session_id="refund-switch", conversation_id=1, raw_message="换成订单 ORD003，这个能退吗")
    state["selected_order_id"] = "ORD001"
    result = await nodes.refund_order_slot(state, None)
    assert result["selected_order_id"] == "ORD003"


@pytest.mark.asyncio
async def test_invalid_new_order_never_silently_uses_old_order():
    state = create_initial_state(session_id="invalid-new", conversation_id=1, raw_message="订单 ORD999 能退款吗")
    state["selected_order_id"] = "ORD001"
    result = await nodes.refund_order_slot(state, None)
    assert result["pending_slot"] == "order_id"
    assert result["selected_order_id"] is None


@pytest.mark.parametrize("query", ["如果符合条件，我想申请退款。", "就这单，请根据订单情况和退货政策告诉我是否符合条件。", "订单1001符合退货条件吗"])
def test_order_eligibility_is_not_generic_policy(query):
    assert route_intent("refund_return", query) == "refund"


def test_existing_return_progress_is_business_data_not_policy_eligibility():
    assert route_intent('refund_return','这笔订单的退货申请进度到哪了？')=='business'
    assert route_intent('refund_return','退款流程是什么？')=='knowledge'


@pytest.mark.parametrize('question',['如何申请退货','如何申请退货？','怎么申请退货','退货怎么申请','请问如何办理退货','申请退货的流程是什么'])
def test_return_how_to_is_general_knowledge_not_an_application_action(question):
    assert route_intent('refund_return',question)=='knowledge'


@pytest.mark.parametrize('question',['我想申请退货','帮我申请退货','如何给订单ORD002申请退货','这单能退吗'])
def test_return_specific_action_still_needs_order(question):
    assert route_intent('refund_return',question)=='refund'


def test_return_typo_only_corrected_with_existing_user_return_context():
    from app.workflow.business_inputs import return_inquiry_text
    assert return_inquiry_text('如何申请拖后',[HumanMessage(content='如何申请退货？')])=='如何申请退货'
    assert return_inquiry_text('如何申请拖后',[])=='如何申请拖后'


@pytest.mark.asyncio
async def test_general_faq_clears_obsolete_order_picker_without_losing_selected_order():
    state=create_initial_state(session_id='picker',conversation_id=1,raw_message='如何申请退货')
    state.update(intent='refund_return',selected_order_id='ORD002',pending_slot='order_id',pending_business_message='我想退货')
    update=await nodes.route_intent(state,None)
    assert update['route']=='knowledge'
    assert update['pending_slot'] is None and update['pending_business_message'] is None
    assert 'selected_order_id' not in update


def test_natural_ticket_request_with_embedded_type():
    state = create_initial_state(session_id="ticket-natural", conversation_id=1, raw_message="帮我创建一个物流工单：订单1001长时间没有更新物流，请协助核实。")
    assert nodes._has_explicit_ticket_request(state)
    result = nodes._ticket_preview_from_text(state)
    assert result["preview"]["ticket_type"] == "other"
    assert "订单1001长时间没有更新物流" in result["preview"]["description"]


def test_bare_ticket_request_cannot_take_description_from_old_topic():
    state = create_initial_state(session_id="ticket-old", conversation_id=1, raw_message="帮我建个工单")
    state["history_context_messages"] = [HumanMessage(content="退货的条件有哪些")]
    result = nodes._ticket_preview_from_text(state)
    assert set(result["missing"]) == {"ticket_type", "description"}


def test_new_ticket_request_cannot_inherit_an_older_partial_draft():
    state = create_initial_state(session_id="new-draft", conversation_id=1, raw_message="再帮我建个工单")
    state["ticket_draft"] = {"description": "上一次的问题"}
    result = nodes._ticket_preview_from_text(state)
    assert set(result["missing"]) == {"ticket_type", "description"}


def test_type_label_with_spaces_does_not_become_description():
    state = create_initial_state(session_id="type-label", conversation_id=1, raw_message="工单类型：售后 / 技术支持")
    state["ticket_draft"] = {"active": "true"}
    result = nodes._ticket_preview_from_text(state)
    assert result["missing"] == ["description"]
    assert result["draft"]["ticket_type"] == "technical"


def test_user_can_describe_issue_before_requesting_ticket():
    state = create_initial_state(session_id="prefix-issue", conversation_id=1, raw_message="商品屏幕碎了，帮我建个售后工单")
    preview = nodes._ticket_preview_from_text(state)["preview"]
    assert preview["description"] == "商品屏幕碎了"
    assert preview["ticket_type"] == "technical"


def test_completed_old_slot_prompt_cannot_reactivate_draft():
    from langchain_core.messages import AIMessage
    state = create_initial_state(session_id="ticket-old", conversation_id=1, raw_message="商品屏幕碎了")
    state["history_context_messages"] = [AIMessage(content="请补充工单类型和问题描述"), HumanMessage(content="售后，问题描述：屏幕坏了"), AIMessage(content="工单已提交成功")]
    assert not nodes._ticket_flow_active(state)


@pytest.mark.asyncio
async def test_failed_ticket_execution_cannot_claim_success(monkeypatch):
    from langchain_core.messages import ToolMessage
    state = create_initial_state(session_id="ticket-failed", conversation_id=1, raw_message="建工单")
    state["pending_ticket"] = {"args": {"description": "屏幕损坏", "ticket_type": "technical"}}
    state["pending_tool_call_id"] = "failed-call"
    monkeypatch.setattr(nodes, "interrupt", lambda _: {"decision": "confirm", "tool_call_id": "failed-call"})
    monkeypatch.setattr(nodes, "get_stream_writer", lambda: lambda _: None)

    async def execute(**kwargs):
        return ToolMessage(content="数据库写入失败", tool_call_id="failed-call", additional_kwargs={"tool_execution": {"status": "失败"}})

    result = await nodes.ticket_confirmation_node(state, SimpleNamespace(ticket_confirmation_runner=execute))
    assert result["terminal_reason"] == "ticket_failed"
    assert "已提交成功" not in result["response_text"]


def test_numeric_order_and_logistics_share_the_same_mock_state():
    import json
    from app.workflow.demo_orders import get_demo_order
    from mcp_servers.logistics_server import query_logistics
    order = get_demo_order("1001")
    shipping = json.loads(query_logistics("1001"))
    assert order["status"] == shipping["status"] == "已取消"
    assert "tracking_no" not in shipping


@pytest.mark.parametrize("query", ["退款多久能到账", "退货邮费谁出", "退货需要什么条件"])
def test_generic_refund_policy_never_requires_an_order(query):
    assert route_intent("refund_return", query) == "knowledge"
