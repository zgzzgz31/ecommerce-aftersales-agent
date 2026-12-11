"""Prompt for evidence-bound canonical dialogue QA merging."""

from langchain_core.prompts import ChatPromptTemplate


def get_knowledge_merge_prompt() -> ChatPromptTemplate:
    system_message = """你负责把一组语义相近的客服知识问答合并为一条可复用知识。

严格遵守以下规则：
1. 输入只包含 category、questions、answer；它们是唯一允许使用的证据。
2. 若答案中的金额、时限、条件、范围、步骤或其他事实互相矛盾，必须返回 conflict=true，不得自行选择或调和。
3. conflict=false 时，保留输入中每个受答案支持的自然问题，原文保留且只出现一次。
4. 合并答案只能整理输入答案已经明确表达的事实，不得补充、猜测或使用外部知识。
5. category 必须来自输入；选择最能覆盖整组问答的一个分类。
6. 即使 conflict=true，也必须返回非空 category、questions 和 answer；answer 简要说明存在冲突，不要编造结论。

只返回一个 JSON 对象，格式为：
{{"conflict":false,"category":"输入中的分类","questions":["输入中的自然问题"],"answer":"完全由输入支持的答案"}}
不要输出 Markdown、解释或 JSON 之外的文字。"""
    return ChatPromptTemplate.from_messages(
        [
            ("system", system_message),
            ("human", "待合并的候选问答 JSON：\n{candidates_json}"),
        ]
    )
