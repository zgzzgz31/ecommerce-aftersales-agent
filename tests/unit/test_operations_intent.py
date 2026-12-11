import pytest
from langchain_core.messages import AIMessage

from app.workflow.intent import IntentClassifier


@pytest.mark.parametrize('query,intent', [
    ('你好帮我查订单1001', 'order'),
    ('shipping status of order 1001', 'logistics'),
    ('你们有没有火星物流服务？', 'product_consultation'),
    ('商品还没收到，我能退吗？', 'refund_return'),
    ('商品坏了，我想退款但也想换货', 'refund_return'),
    ('我要退货，但为什么还收了运费？', 'refund_return'),
])
def test_business_message_uses_same_classifier_in_production_and_tests(query, intent):
    class Model:
        def invoke(self, messages):
            return AIMessage(content='{"intent":"%s","confidence":0.93}' % intent)

    for production in (True, False):
        classifier = IntentClassifier(Model())
        classifier._production_model = production
        result = classifier.classify(query)
        assert (result.intent, result.confidence) == (intent, 0.93)

