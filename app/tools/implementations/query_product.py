"""商品查询工具"""
import json
import random
from langchain_core.tools import tool


@tool
async def query_product(product_id: str) -> str:
    """
    按商品 ID 查询演示商品的价格和库存。仅用于 PROD001 这类商品 ID；
    MEW-X100 这类型号的功率、接口、重量、颜色等型号规格必须使用 query_faq。

    Args:
        product_id: 商品 ID，例如：PROD001

    Returns:
        商品详细信息（JSON格式）
    """
    # 随机生成商品数据（演示用）
    categories = ["手机数码", "家用电器", "电脑办公", "家居生活", "运动户外"]

    products_pool = [
        ("iPhone 15 Pro", "旗舰智能手机，A17 Pro芯片，钛金属边框"),
        ("小米电视", "4K超高清智能电视，120Hz刷新率"),
        ("戴森吸尘器", "无线吸尘器，强劲吸力，长续航"),
        ("华为笔记本", "轻薄本，触控屏，长续航"),
        ("索尼耳机", "无线降噪耳机，Hi-Res音质")
    ]

    name, description = random.choice(products_pool)

    product_data = {
        "product_id": product_id,
        "name": name,
        "category": random.choice(categories),
        "price": round(random.uniform(500, 15000), 2),
        "stock": random.randint(0, 500),
        "description": description
    }

    return json.dumps(product_data, ensure_ascii=False)
