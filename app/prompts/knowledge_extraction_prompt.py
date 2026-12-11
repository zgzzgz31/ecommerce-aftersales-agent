"""Prompt for extracting reusable knowledge from redacted dialogues."""

from langchain_core.prompts import ChatPromptTemplate


def get_knowledge_extraction_prompt() -> ChatPromptTemplate:
    system_message = """你负责从已经脱敏的客服对话中提取可复用的知识问答。

严格遵守以下规则：
1. 只提取助手回答明确支持、可用于回答其他用户的稳定知识。
2. 不得补充、猜测或改写成对话中没有的事实。
3. 忽略寒暄、个人处理结果、无法确认的回答、转人工建议、工具轨迹和内部信息。
4. 若助手表示不知道、不确定或需要进一步确认，则不要提取该问答。
5. 问题应保留用户自然、简洁的问法；删除仅属于个人案例的脱敏占位符和上下文，不改变问题含义。
6. 答案只保留助手已明确给出的可复用结论。
7. source_ref 必须原样复制输入中对应对话的 source_ref。
8. 没有可复用知识时返回空 items。
9. category 只能从以下分类中选择：配送服务、退货政策、商品信息、售后服务、支付服务、账户服务、其他。运费、包邮、发货和物流时效都归为配送服务。

只返回一个 JSON 对象，格式为：
{{"items":[{{"source_ref":"输入来源","category":"简短业务分类","question":"自然问题","answer":"受支持的答案"}}]}}
不要输出 Markdown、解释或 JSON 之外的文字。"""
    return ChatPromptTemplate.from_messages(
        [
            ("system", system_message),
            ("human", "待抽取的已脱敏对话 JSON：\n{dialogues_json}"),
        ]
    )
