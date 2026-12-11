"""查询类工具单元测试"""
import json
import pytest
from app.tools.implementations import query_order, query_product
from app.workflow.demo_orders import get_demo_order


class TestQueryOrder:
    """订单查询工具测试"""

    @pytest.mark.asyncio
    async def test_query_order_returns_valid_json(self):
        """测试返回有效的JSON"""
        result = await query_order.ainvoke({"order_id": "ORD001"})

        # 验证返回值是字符串
        assert isinstance(result, str)

        # 验证可以解析为JSON
        data = json.loads(result)
        assert isinstance(data, dict)

    @pytest.mark.asyncio
    async def test_query_order_contains_required_fields(self):
        """测试返回数据包含必需字段"""
        result = await query_order.ainvoke({"order_id": "ORD002"})
        data = json.loads(result)

        # 验证必需字段存在
        assert "order_id" in data
        assert "status" in data
        assert "product" in data
        assert "amount" in data
        assert "order_time" in data

        # 验证字段类型
        assert isinstance(data["order_id"], str)
        assert isinstance(data["status"], str)
        assert isinstance(data["product"], str)
        assert isinstance(data["amount"], (int, float))
        assert isinstance(data["order_time"], str)

    @pytest.mark.asyncio
    async def test_query_order_status_values(self):
        """测试订单状态值在预期范围内"""
        valid_statuses = ["待付款", "待发货", "运输中", "已签收", "已取消"]

        # 测试多次以覆盖随机值
        for _ in range(10):
            result = await query_order.ainvoke({"order_id": "ORD003"})
            data = json.loads(result)
            assert data["status"] in valid_statuses

    @pytest.mark.asyncio
    async def test_query_order_preserves_order_id(self):
        """测试返回的订单号与输入一致"""
        order_id = "ORD12345"
        result = await query_order.ainvoke({"order_id": order_id})
        data = json.loads(result)
        assert data["order_id"] == order_id

    @pytest.mark.asyncio
    async def test_query_order_matches_the_shared_refund_order_fixture(self):
        data = json.loads(await query_order.ainvoke({"order_id": "ORD001"}))
        order = get_demo_order("ORD001")

        assert order is not None
        assert data["product"] == order["product"]
        assert data["status"] == order["status"]
        assert data["amount"] == order["amount"]
        assert data == json.loads(await query_order.ainvoke({"order_id": "ORD001"}))


class TestQueryProduct:
    """商品查询工具测试"""

    @pytest.mark.asyncio
    async def test_query_product_returns_valid_json(self):
        """测试返回有效的JSON"""
        result = await query_product.ainvoke({"product_id": "PROD001"})

        assert isinstance(result, str)
        data = json.loads(result)
        assert isinstance(data, dict)

    @pytest.mark.asyncio
    async def test_query_product_contains_required_fields(self):
        """测试返回数据包含必需字段"""
        result = await query_product.ainvoke({"product_id": "PROD002"})
        data = json.loads(result)

        # 验证必需字段
        assert "product_id" in data
        assert "name" in data
        assert "category" in data
        assert "price" in data
        assert "stock" in data
        assert "description" in data

        # 验证字段类型
        assert isinstance(data["product_id"], str)
        assert isinstance(data["name"], str)
        assert isinstance(data["category"], str)
        assert isinstance(data["price"], (int, float))
        assert isinstance(data["stock"], int)
        assert isinstance(data["description"], str)

    @pytest.mark.asyncio
    async def test_query_product_price_range(self):
        """测试商品价格在合理范围内"""
        result = await query_product.ainvoke({"product_id": "PROD003"})
        data = json.loads(result)

        # 价格应在500-15000之间
        assert 500 <= data["price"] <= 15000

    @pytest.mark.asyncio
    async def test_query_product_stock_non_negative(self):
        """测试库存为非负数"""
        result = await query_product.ainvoke({"product_id": "PROD004"})
        data = json.loads(result)

        assert data["stock"] >= 0

    @pytest.mark.asyncio
    async def test_query_product_preserves_product_id(self):
        """测试返回的商品ID与输入一致"""
        product_id = "PROD99999"
        result = await query_product.ainvoke({"product_id": product_id})
        data = json.loads(result)
        assert data["product_id"] == product_id
