import pytest

from app.workflow.intent import IntentClassifier, route_intent


@pytest.mark.parametrize(
    ("intent", "route"),
    [
        ("logistics", "business"),
        ("order", "business"),
        ("product_consultation", "knowledge"),
        ("refund_return", "refund"),
        ("after_sales", "refund"),
        ("complaint", "complaint"),
        ("chitchat", "chitchat"),
        ("other", "other"),
    ],
)
def test_route_intent_is_pure_and_exhaustive(intent, route):
    assert route_intent(intent) == route


@pytest.mark.parametrize("query", ["退换货政策", "退款规则是什么", "退货需要什么条件"])
def test_refund_policy_questions_route_to_knowledge(query):
    assert route_intent("refund_return", query) == "knowledge"


@pytest.mark.parametrize("query", ["我要退款", "订单 ORD001 这个能退吗"])
def test_refund_actions_still_route_to_order_flow(query):
    assert route_intent("refund_return", query) == "refund"


def test_contacting_human_uses_complaint_entry_without_model_guessing():
    result = IntentClassifier._fast_path("联系人工")

    assert result.intent == "complaint"
    assert result.confidence == 1.0
