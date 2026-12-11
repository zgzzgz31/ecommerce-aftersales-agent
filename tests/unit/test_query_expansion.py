import pytest
from langchain_core.messages import AIMessage

from app.workflow.query_expansion import QueryExpansionService


class FakeModel:
    def __init__(self, content):
        self.content = content
        self.calls = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        return AIMessage(content=self.content)


@pytest.mark.asyncio
async def test_refund_expansion_normalizes_deduplicates_and_caps_three():
    model = FakeModel('{"queries":["  怎么退款 ","退货流程","怎么退款","","退款申请","第五个"]}')
    result = await QueryExpansionService(model).expand("退款", "refund_return")
    assert result.queries == ("怎么退款", "退货流程", "退款申请")
    assert model.calls


@pytest.mark.asyncio
async def test_after_sales_expansion_calls_model():
    model = FakeModel('{"queries":["售后维修","保修政策"]}')
    result = await QueryExpansionService(model).expand("售后", "after_sales")
    assert result.queries == ("售后维修", "保修政策")


@pytest.mark.asyncio
@pytest.mark.parametrize("intent", ["logistics", "product_consultation"])
async def test_logistics_product_do_not_expand(intent):
    model = FakeModel('{"queries":["should not be used"]}')
    result = await QueryExpansionService(model).expand("  查询物流  ", intent)
    assert result.queries == ("查询物流",)
    assert model.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [
    'not json',
    '{"queries":"退款"}',
    '{"queries":["a"],"extra":"x"}',
    '{"queries":["a"],"queries":["b"]}',
])
async def test_malformed_expansion_falls_back(content):
    model = FakeModel(content)
    result = await QueryExpansionService(model).expand("  退款  ", "refund_return")
    assert result.queries == ("退款",)


@pytest.mark.asyncio
async def test_invalid_late_array_item_falls_back_even_after_three_valid_queries():
    model = FakeModel('{"queries":["a","b","c",42, "d"]}')
    result = await QueryExpansionService(model).expand("  退款  ", "refund_return")
    assert result.queries == ("退款",)
