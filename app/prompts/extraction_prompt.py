"""结构化提取 Prompt 模板"""
from langchain_core.prompts import ChatPromptTemplate


def get_extraction_prompt() -> ChatPromptTemplate:
    """获取结构化提取 Prompt 模板"""

    system_message = """从用户售后描述中提取关键信息。如果某些字段无法从文本中获取，则设为 null。

请提取以下信息：
- 订单号
- 商品信息（名称/SKU）
- 诉求类型（退款申请/换货申请/维修申请/物流查询/产品咨询/质量投诉/服务投诉/其他）
- 问题描述
- 期望解决方案
- 紧急程度（高/中/低）
- 情绪（负面/中性/正面）
- 联系方式

Return only a JSON object that matches the requested fields."""

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_message),
        ("human", "用户描述：\n{text}")
    ])

    return prompt
