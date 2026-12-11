"""物流查询工具"""
import json
import random
from datetime import datetime, timedelta
from langchain_core.tools import tool


@tool
async def query_logistics(order_id: str) -> str:
    """
    查询物流信息

    Args:
        order_id: 订单号，例如：ORD001

    Returns:
        物流详细信息（JSON格式）
    """
    # 随机生成物流数据（演示用）
    couriers = ["顺丰速运", "京东物流", "中通快递", "圆通速递", "韵达快递"]
    locations = [
        "北京市朝阳区分拨中心",
        "上海市浦东新区配送站",
        "广州市天河区中转站",
        "深圳市南山区派送中",
        "杭州市西湖区仓库"
    ]
    statuses = ["已揽收", "运输中", "派送中", "已签收"]

    # 生成预计送达时间（1-3天后）
    days_later = random.randint(1, 3)
    estimated_delivery = datetime.now() + timedelta(days=days_later)

    # 生成快递单号
    tracking_no = f"SF{random.randint(1000000000, 9999999999)}"

    logistics_data = {
        "order_id": order_id,
        "courier": random.choice(couriers),
        "tracking_no": tracking_no,
        "current_location": random.choice(locations),
        "status": random.choice(statuses),
        "estimated_delivery": estimated_delivery.strftime("%Y-%m-%d")
    }

    return json.dumps(logistics_data, ensure_ascii=False)
