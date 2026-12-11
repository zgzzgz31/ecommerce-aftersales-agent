"""Deterministic mock logistics MCP server."""

import json
import random
from datetime import date, timedelta

from mcp.server.fastmcp import FastMCP
from mcp_servers.mock_orders import get_demo_order


mcp = FastMCP(
    "logistics",
    host="0.0.0.0",
    port=9101,
    stateless_http=True,
    json_response=True,
)


@mcp.tool()
def query_logistics(order_id: str) -> str:
    """Return deterministic mock shipping information for an order."""
    rng = random.Random(order_id)
    couriers = ("顺丰速运", "圆通速递", "中通快递", "韵达快递")
    locations = ("上海市浦东新区配送站", "深圳市南山区派送中", "杭州市西湖区转运中心")
    statuses = ("运输中", "已揽收", "派送中")
    eta = date(2026, 10, 12) + timedelta(days=rng.randrange(5))
    order = get_demo_order(order_id)
    shipping_status = order["status"] if order else rng.choice(statuses)
    if shipping_status in {"待付款", "待发货", "已取消"}:
        return json.dumps({
            "order_id": order_id, "status": shipping_status,
            "status_text": "订单尚未发货，暂无物流轨迹" if shipping_status != "已取消" else "订单已取消，无在途物流轨迹",
        }, ensure_ascii=False)
    payload = {
        "order_id": order_id,
        "courier": rng.choice(couriers),
        "tracking_no": f"SF{rng.randrange(10**9, 10**10)}",
        "current_location": rng.choice(locations),
        "status": shipping_status,
        "status_text": "包裹已签收" if shipping_status == "已签收" else "包裹正在运输中，请留意后续派送通知",
        "estimated_delivery": eta.isoformat(),
    }
    return json.dumps(payload, ensure_ascii=False)


def main() -> None:
    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
