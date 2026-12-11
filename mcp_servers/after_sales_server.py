"""Deterministic mock after-sales MCP server."""

import json
import random

from mcp.server.fastmcp import FastMCP


mcp = FastMCP(
    "after-sales",
    host="0.0.0.0",
    port=9102,
    stateless_http=True,
    json_response=True,
)


@mcp.tool()
def query_warranty(order_id: str) -> str:
    """Return deterministic mock warranty information for an order."""
    rng = random.Random(f"warranty:{order_id}")
    years = (1, 2)
    payload = {
        "order_id": order_id,
        "warranty_period": f"{rng.choice(years)}年",
        "warranty_status": "质保有效",
        "status_text": "商品仍在保修期内，可联系售后申请检测或维修",
        "coverage": "非人为质量问题支持免费维修",
    }
    return json.dumps(payload, ensure_ascii=False)


@mcp.tool()
def query_return_progress(order_id: str) -> str:
    """Return deterministic mock return progress for an order."""
    rng = random.Random(f"return:{order_id}")
    stages = (
        ("审核中", "退货申请已提交，客服正在审核"),
        ("待寄回", "申请已通过，请按指引寄回商品"),
        ("验货中", "商品已寄回，售后正在验货"),
        ("退款处理中", "验货通过，退款将在3-5个工作日内到账"),
    )
    status, status_text = rng.choice(stages)
    payload = {
        "order_id": order_id,
        "return_status": status,
        "status_text": status_text,
        "refund_method": "原支付渠道",
    }
    return json.dumps(payload, ensure_ascii=False)


def main() -> None:
    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
