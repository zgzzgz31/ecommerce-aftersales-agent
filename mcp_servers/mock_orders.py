"""Stable order fixtures used by the formal workflow demo and selector."""

from typing import TypedDict
from datetime import datetime, timedelta
import random
import re


class DemoOrder(TypedDict):
    order_id: str
    product: str
    status: str
    amount: float


_DEMO_ORDERS: tuple[DemoOrder, ...] = (
    {"order_id": "ORD001", "product": "无线耳机", "status": "运输中", "amount": 299.0},
    {"order_id": "ORD002", "product": "智能手表", "status": "已签收", "amount": 599.0},
    {"order_id": "ORD003", "product": "空气净化器", "status": "待发货", "amount": 899.0},
)


def list_demo_orders() -> list[DemoOrder]:
    """Return fresh dictionaries so callers cannot mutate the fixture."""

    return [dict(order) for order in _DEMO_ORDERS]


def get_demo_order(order_id: str) -> DemoOrder | None:
    """Return a fresh copy of a matching demo order, if it exists."""

    for order in _DEMO_ORDERS:
        if order["order_id"] == order_id:
            return dict(order)
    if isinstance(order_id, str) and re.fullmatch(r"\d{4,20}", order_id):
        return mock_order(order_id)
    return None


def mock_order(order_id: str) -> dict:
    """Single deterministic mock source for order/refund numeric ids."""
    rng = random.Random(order_id)
    order_time = datetime(2026, 10, 16) - timedelta(days=rng.randint(0, 7))
    return {
        "order_id": order_id,
        "status": rng.choice(["待付款", "待发货", "运输中", "已签收", "已取消"]),
        "product": rng.choice(["iPhone 15 Pro 256GB", "小米电视 65英寸", "戴森吸尘器 V12", "华为 MateBook X Pro", "索尼 WH-1000XM5 降噪耳机"]),
        "amount": round(rng.uniform(100, 10000), 2),
        "order_time": order_time.strftime("%Y-%m-%d %H:%M:%S"),
    }
