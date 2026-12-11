"""订单查询工具"""
import json
from langchain_core.tools import tool
from app.workflow.demo_orders import get_demo_order, mock_order


@tool
async def query_order(order_id: str) -> str:
    """
    查询订单信息

    Args:
        order_id: 订单号，例如：ORD001

    Returns:
        订单详细信息（JSON格式）
    """
    shared_order = get_demo_order(order_id)
    if shared_order is not None:
        order_data = {
            **shared_order,
            "order_time": shared_order.get("order_time", "2026-10-16 00:00:00"),
        }
        return json.dumps(order_data, ensure_ascii=False)

    return json.dumps(mock_order(order_id), ensure_ascii=False)
