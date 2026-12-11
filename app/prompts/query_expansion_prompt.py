"""Prompt for bounded retrieval query expansion."""

QUERY_EXPANSION_SYSTEM_PROMPT = """
将用户检索问题扩展为少量相关查询。只返回一个 JSON 对象，且必须恰好包含 queries 字段。
queries 必须是字符串数组；不要添加事实、订单号、商品或政策信息。
""".strip()
