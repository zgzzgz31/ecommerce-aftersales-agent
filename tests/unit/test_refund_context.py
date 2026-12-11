from langchain_core.messages import AIMessage, HumanMessage

from app.workflow.refund_context import refund_user_conditions, says_no_order


def test_conditions_use_user_statements_and_do_not_require_an_exact_date():
    state={'selected_order_id':'ORD002','raw_message':'签收日期是满足的，你直接帮我退货',
           'history_context_messages':[HumanMessage(content='我想申请退货'),
               AIMessage(content='假定用户已经使用，包装破损'),
               HumanMessage(content='没有问题是七天内，并且商品没有使用，包装完好')]}
    assert refund_user_conditions(state)=={'within_window':True,'unused':True,'packaging_intact':True}


def test_new_order_does_not_inherit_old_order_conditions():
    state={'selected_order_id':'ORD003','raw_message':'订单ORD003能退吗',
           'history_context_messages':[HumanMessage(content='订单ORD002签收七天内，未使用且包装完好')]}
    assert refund_user_conditions(state)=={}


def test_latest_negative_correction_replaces_positive_statement():
    state={'selected_order_id':'ORD002','raw_message':'更正一下，超过7天了，已经用过，包装破损',
           'history_context_messages':[HumanMessage(content='订单ORD002签收七天内，未使用且包装完好')]}
    assert refund_user_conditions(state)=={'within_window':False,'unused':False,'packaging_intact':False}


def test_missing_order_number_does_not_mean_empty_order_list():
    assert not says_no_order('我没有订单号，想申请退货')
    assert not says_no_order('找不到订单号了')
    assert says_no_order('我没有订单，想申请退货')
    assert says_no_order('订单列表是空的')


def test_negated_damage_and_not_exceeding_window_are_not_misread_as_failures():
    state={'selected_order_id':'ORD002','raw_message':'签收不超过7天，没有用过，包装没有破损',
           'history_context_messages':[]}
    assert refund_user_conditions(state)=={'within_window':True,'unused':True,'packaging_intact':True}


def test_uncertain_conditions_are_not_promoted_to_facts():
    state={'selected_order_id':'ORD002','raw_message':'不确定是不是七天内，不知道包装是否完好',
           'history_context_messages':[]}
    assert refund_user_conditions(state)=={}
