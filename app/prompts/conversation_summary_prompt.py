"""Prompt used for append-only conversation summaries.

The prompt deliberately asks for plain text.  The input is surrounded by
delimiters so arbitrary user text cannot change the instructions given to the
summary model.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any


def _content(item: Any) -> str:
    return str(getattr(item, "content", item) or "").strip()


def _role(item: Any) -> str:
    role = str(getattr(item, "role", "") or "").lower()
    if role == "user":
        return "用户"
    if role == "assistant":
        return "客服"
    if role == "tool":
        return f"工具({getattr(item, 'tool_name', None) or 'unknown'})"
    return role or "消息"


def build_conversation_summary_prompt(
    messages: Sequence[Any] = (),
    existing_summaries: Iterable[Any] = (),
) -> str:
    """Build a bounded, injection-resistant summary prompt.

    Existing summaries are supplied as read-only background.  They are never
    described as material to merge, so every newly created segment only
    summarizes the message range passed by the caller.
    """

    source = "\n".join(
        f"[{_role(item)}] {_content(item)}" for item in messages if _content(item)
    )
    background = "\n".join(_content(item) for item in existing_summaries if _content(item))
    if not source:
        source = "(本批次没有可摘要的消息)"
    if not background:
        background = "(无)"

    return f"""你是客服会话摘要器。请只根据“本次待摘要消息”提炼一段中文事实摘要，输出摘要正文，不要输出 JSON、标题、解释或前后引号。

允许保留：对话中明确出现的商品/型号、订单号、手机号、用户明确诉求、已经给出的处理结果、仍未解决的问题。
禁止：补写对话没有出现的事实；猜测、评价、承诺；寒暄、客套和无信息闲聊；把只存在于历史摘要里的内容当成本批次新事实。
长度控制在 50 到 200 个中文字符；本批次没有事实时输出空字符串。

<existing_summaries_read_only>
{background}
</existing_summaries_read_only>

<messages_to_summarize>
{source}
</messages_to_summarize>
"""


def get_conversation_summary_prompt(messages: Sequence[Any] = (), existing_summaries: Iterable[Any] = ()) -> str:
    """Compatibility alias used by callers and tests."""

    return build_conversation_summary_prompt(messages, existing_summaries)


__all__ = ["build_conversation_summary_prompt", "get_conversation_summary_prompt"]
