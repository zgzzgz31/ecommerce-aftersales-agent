import json
import os

import pytest
from langchain_core.messages import AIMessage

os.environ.setdefault("OPENAI_API_BASE", "https://example.test/v1")
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("MODEL_NAME", "test-model")
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///test.db")

from app.prompts.workflow_intent_prompt import WORKFLOW_INTENT_SYSTEM_PROMPT
from app.workflow.intent import IntentClassifier


class StubModel:
    def __init__(self, content):
        self.content = content
        self.inputs = []

    def invoke(self, messages):
        self.inputs.append(messages)
        return AIMessage(content=self.content)


def test_explicit_return_progress_does_not_fall_into_other_when_model_is_offline():
    class Offline:
        def invoke(self,*args):raise ConnectionError('offline')
    assert IntentClassifier(Offline()).classify('这笔订单的退货申请进度到哪了？').intent=='refund_return'


@pytest.mark.parametrize(
    ("message", "intent"),
    [
        ("我的快递到哪里了？", "logistics"),
        ("请帮我查一下订单状态", "order"),
        ("这款适合敏感肌吗？", "product_consultation"),
        ("买的商品可以退货吗？", "refund_return"),
        ("商品收到后无法开机", "after_sales"),
        ("你们服务太差了，我要投诉", "complaint"),
        ("今天天气真不错", "chitchat"),
        ("我想问一个你们没有覆盖的问题", "other"),
    ],
)
def test_classifier_returns_intent_and_confidence(message, intent):
    model = StubModel(json.dumps({"intent": intent, "confidence": 0.91}))
    result = IntentClassifier(model=model).classify(message)
    assert result.intent == intent
    assert result.confidence == 0.91
    assert not hasattr(result, "reason")
    assert len(model.inputs) == 1


@pytest.mark.parametrize(
    "message",
    [
        "商品还没收到，我能退吗？",
        "订单怎么还没到，商品适合送人吗？",
        "商品坏了，我想退款但也想换货",
    ],
)
def test_ambiguous_boundary_cases_with_low_confidence_use_other(message):
    result = IntentClassifier(
        model=StubModel(json.dumps({"intent": "refund_return", "confidence": 0.69}))
    ).classify(message)
    assert result.intent == "other"
    assert result.confidence == 0.0


def test_shipping_fee_fast_path_yields_to_mixed_refund_boundary():
    model = StubModel(json.dumps({"intent": "refund_return", "confidence": 0.69}))

    result = IntentClassifier(model=model).classify("我要退货，但为什么还收了运费？")

    assert result.intent == "other"
    assert result.confidence == 0.0
    assert len(model.inputs) == 1


@pytest.mark.parametrize(
    "content",
    [
        "{not json}",
        '{"intent":"not_a_label","confidence":0.91}',
        '{"intent":"order","confidence":0.91,"route":"business"}',
        '{"intent":"order"}',
        '{"intent":3,"confidence":0.91}',
        '{"intent":"order","confidence":"0.91"}',
        '{"intent":"order","confidence":true}',
        '{"intent":"order","confidence":null}',
        '{"intent":"order","confidence":-0.01}',
        '{"intent":"order","confidence":1.01}',
        '{"intent":"logistics","intent":"complaint","confidence":0.91}',
    ],
)
def test_malformed_model_output_falls_back_to_other(content):
    result = IntentClassifier(model=StubModel(content)).classify("用户消息不应写入日志")
    assert result.intent == "other"
    assert result.confidence == 0.0


def test_classifier_accepts_one_optional_json_code_fence():
    result = IntentClassifier(
        model=StubModel('```json\n{"intent":"order","confidence":0.8}\n```')
    ).classify("订单状态")
    assert result.intent == "order"
    assert result.confidence == 0.8


def test_confidence_at_threshold_is_retained():
    result = IntentClassifier(
        model=StubModel('{"intent":"order","confidence":0.70}')
    ).classify("订单状态")
    assert result.intent == "order"
    assert result.confidence == 0.70


def test_prompt_requires_all_labels_uncertainty_fallback_boundaries_and_exact_schema():
    for label in (
        "logistics", "order", "product_consultation", "refund_return",
        "after_sales", "complaint", "chitchat", "other",
    ):
        assert label in WORKFLOW_INTENT_SYSTEM_PROMPT
    assert "不确定" in WORKFLOW_INTENT_SYSTEM_PROMPT
    assert "商品还没收到，我能退吗" in WORKFLOW_INTENT_SYSTEM_PROMPT
    assert "商品坏了，我想退款但也想换货" in WORKFLOW_INTENT_SYSTEM_PROMPT
    assert '用户：商品还没收到，我能退吗？' in WORKFLOW_INTENT_SYSTEM_PROMPT
    assert '助手：{"intent":"refund_return","confidence":0.96}' in WORKFLOW_INTENT_SYSTEM_PROMPT
    assert '用户：我要退货，但为什么还收了运费？' in WORKFLOW_INTENT_SYSTEM_PROMPT
    assert '助手：{"intent":"refund_return","confidence":0.95}' in WORKFLOW_INTENT_SYSTEM_PROMPT
    assert "只返回一个 JSON 对象" in WORKFLOW_INTENT_SYSTEM_PROMPT
    assert '"intent"' in WORKFLOW_INTENT_SYSTEM_PROMPT
    assert '"confidence"' in WORKFLOW_INTENT_SYSTEM_PROMPT
    assert '"reason"' not in WORKFLOW_INTENT_SYSTEM_PROMPT
    assert '"route"' not in WORKFLOW_INTENT_SYSTEM_PROMPT


def test_fast_paths_return_confidence_one_without_calling_model():
    class MustNotCall:
        def invoke(self, _messages):
            raise AssertionError("fast path should not call the LLM")

    classifier = IntentClassifier(MustNotCall())
    greeting = classifier.classify("你好")
    shipping = classifier.classify("邮费是多少")
    assert greeting.intent == "chitchat"
    assert greeting.confidence == 1.0
    assert shipping.intent == "product_consultation"
    assert shipping.confidence == 1.0


@pytest.mark.parametrize(
    "message",
    [
        "\u5ba2\u670d\u4e0a\u73ed\u65f6\u95f4\u662f\u591a\u5c11\uff1f",
        "\u4f60\u4eec\u5ba2\u670d\u51e0\u70b9\u4e0a\u73ed\uff1f",
        "\u600e\u4e48\u8054\u7cfb\u4eba\u5de5\u5ba2\u670d\uff1f",
    ],
)
def test_customer_service_information_routes_to_knowledge_without_llm(message):
    class MustNotCall:
        def invoke(self, _messages):
            raise AssertionError("known FAQ wording should use deterministic routing")

    classifier = IntentClassifier()
    classifier.model = MustNotCall()
    result = classifier.classify(message)

    assert result.intent == "product_consultation"
    assert result.confidence == 1.0


def test_explicit_complaint_about_customer_service_still_routes_to_complaint():
    result = IntentClassifier._fast_path("\u6211\u8981\u6295\u8bc9\u4f60\u4eec\u5ba2\u670d")

    assert result is not None
    assert result.intent == "complaint"


def test_plain_ticket_request_routes_to_agent_instead_of_complaint_actions():
    from app.workflow.intent import route_intent

    assert route_intent("complaint", "帮我创建工单") == "business"


def test_ticket_request_with_complaint_context_still_routes_to_complaint_actions():
    from app.workflow.intent import route_intent

    assert route_intent("complaint", "我要投诉，帮我创建工单") == "complaint"


def test_ticket_request_with_complaint_ticket_type_stays_in_agent_workflow():
    from app.workflow.intent import route_intent

    query = "帮我创建工单，工单类型是投诉，问题描述是客服态度问题"
    assert route_intent("complaint", query) == "business"


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("\u90ae\u8d39\u662f\u591a\u5c11", "product_consultation"),
        ("\u8fd0\u8d39\u600e\u4e48\u7b97", "product_consultation"),
        ("\u8ba2\u5355 ORD001 \u7684\u7269\u6d41\u5230\u54ea\u4e86", "logistics"),
        ("\u6211\u8981\u9000\u6b3e", "refund_return"),
        ("\u8fd9\u4e2a\u5546\u54c1\u600e\u4e48\u552e\u540e", "after_sales"),
        ("\u6211\u8981\u6295\u8bc9", "complaint"),
    ],
)
def test_fast_path_classifies_normal_utf8_customer_messages(message, expected):
    result = IntentClassifier._fast_path(message)
    assert result is not None
    assert result.intent == expected


def test_labeled_12_case_sample_is_reproducible():
    cases = [
        ("我的快递到哪里了？", '{"intent":"logistics","confidence":0.95}', "logistics", 0.95),
        ("请帮我查一下订单状态", '{"intent":"order","confidence":0.95}', "order", 0.95),
        ("这款适合敏感肌吗？", '{"intent":"product_consultation","confidence":0.95}', "product_consultation", 0.95),
        ("买的商品可以退货吗？", '{"intent":"refund_return","confidence":0.95}', "refund_return", 0.95),
        ("商品收到后无法开机", '{"intent":"after_sales","confidence":0.95}', "after_sales", 0.95),
        ("你们服务太差了，我要投诉", '{"intent":"complaint","confidence":0.95}', "complaint", 0.95),
        ("今天天气真不错", '{"intent":"chitchat","confidence":0.95}', "chitchat", 0.95),
        ("我想问一个你们没有覆盖的问题", '{"intent":"other","confidence":0.95}', "other", 0.95),
        ("商品还没收到，我能退吗？", '{"intent":"refund_return","confidence":0.69}', "other", 0.0),
        ("订单怎么还没到，商品适合送人吗？", '{"intent":"order","confidence":0.69}', "other", 0.0),
        ("商品坏了，我想退款但也想换货", '{"intent":"after_sales","confidence":0.69}', "other", 0.0),
        ("用户消息不应写入日志", "{not json}", "other", 0.0),
    ]

    actual = [
        IntentClassifier(model=StubModel(stub_output)).classify(message)
        for message, stub_output, _, _ in cases
    ]

    assert [(result.intent, result.confidence) for result in actual] == [
        (expected_intent, expected_confidence)
        for _, _, expected_intent, expected_confidence in cases
    ]
