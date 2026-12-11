"""Build the bounded three-layer prompt projection for one conversation."""

from __future__ import annotations

import re
from collections import OrderedDict
from collections.abc import Sequence
from typing import Any

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.utils import trim_messages

from app.services.context_types import (
    ContextBoundaries,
    ContextLimits,
    ContextMessage,
    ContextProjection,
)
from app.services.token_budget import TokenEstimator


class ContextManager:
    """Create model and history views without mutating complete conversation history."""

    # This is intentionally a character bound, rather than a token bound.  The
    # resulting message is passed through the normal token estimator afterwards.
    ASSISTANT_PREFIX_CHARS = 80

    def __init__(self, *, estimator: Any | None = None):
        self.estimator = estimator or TokenEstimator()

    @staticmethod
    def _numeric_id(value: int | str) -> int | None:
        if isinstance(value, bool):
            return int(value)
        if isinstance(value, int):
            return value
        text = str(value)
        if text.isdigit():
            return int(text)
        match = re.search(r"(\d+)$", text)
        return int(match.group(1)) if match else None

    @classmethod
    def _in_interval(
        cls,
        message_id: int | str,
        lower: int | None,
        upper: int | None,
    ) -> bool:
        value = cls._numeric_id(message_id)
        if value is None:
            return lower is None and upper is None
        return (lower is None or value > lower) and (upper is None or value <= upper)

    @staticmethod
    def _summary_content(summary: Any) -> str:
        return str(getattr(summary, "content", summary) or "").strip()

    def _to_message(self, message: ContextMessage, *, compressed: bool = False) -> BaseMessage:
        content = message.content
        if compressed:
            if message.role == "assistant":
                content = content[: self.ASSISTANT_PREFIX_CHARS]
            elif message.role == "tool":
                content = f"[工具结果已执行：{message.tool_name or 'unknown'}]"

        if message.role == "user":
            return HumanMessage(content=content)
        if message.role == "assistant":
            return AIMessage(content=content)
        if message.role == "tool":
            # Context-only tool messages do not necessarily have a persisted
            # tool_call_id, so use a stable synthetic id for the projection.
            return ToolMessage(
                content=content,
                tool_call_id=f"context-tool-{message.id}",
                name=message.tool_name,
            )
        raise ValueError(f"unsupported context role: {message.role}")

    def render_half_compressed(self, message: ContextMessage) -> BaseMessage:
        """Render one layer-2 message using the role-specific compression rules."""

        return self._to_message(message, compressed=True)

    @staticmethod
    def _groups(messages: Sequence[ContextMessage]) -> list[list[ContextMessage]]:
        groups: "OrderedDict[int, list[ContextMessage]]" = OrderedDict()
        for message in messages:
            groups.setdefault(message.turn_index, []).append(message)
        return list(groups.values())

    @staticmethod
    def _complete_group(group: Sequence[ContextMessage]) -> bool:
        roles = {message.role for message in group}
        return "user" in roles and "assistant" in roles

    def _trim_messages(self, messages: list[BaseMessage], limit: int) -> list[BaseMessage]:
        if limit <= 0 or not messages:
            return []
        counter = self.estimator.estimate_messages
        if counter(messages) <= limit:
            return messages
        trimmed = trim_messages(
            messages,
            max_tokens=limit,
            token_counter=counter,
            strategy="last",
            start_on="human",
            allow_partial=False,
        )
        # A projection must start at a human turn.  LangChain can return a
        # leading tool/AI message when a custom token counter is very coarse.
        while trimmed and not isinstance(trimmed[0], HumanMessage):
            trimmed.pop(0)
        return trimmed

    def _layer1(self, messages: list[ContextMessage], limit: int) -> list[BaseMessage]:
        if limit <= 0:
            return []
        groups = self._groups(messages)
        selected: list[list[ContextMessage]] = []
        used = 0
        for group in reversed(groups):
            # Do not leave a half turn at the oldest boundary.  Tool-only
            # messages are retained when they belong to a complete turn.
            if not self._complete_group(group):
                continue
            rendered = [self._to_message(item) for item in group]
            group_tokens = self.estimator.estimate_messages(rendered)
            if selected and used + group_tokens > limit:
                break
            if not selected and group_tokens > limit:
                # There is no useful complete turn that fits.  Returning an
                # empty layer is preferable to splitting a turn or mutating it.
                break
            selected.append(group)
            used += group_tokens
        selected.reverse()
        rendered = [self._to_message(item) for group in selected for item in group]
        return self._trim_messages(rendered, limit)

    def _layer2(self, messages: list[ContextMessage], limit: int) -> list[BaseMessage]:
        rendered = [self.render_half_compressed(message) for message in messages]
        return self._trim_messages(rendered, limit)

    def build_projection(
        self,
        *,
        system_message: SystemMessage,
        messages: Sequence[ContextMessage],
        summaries: Sequence[Any],
        current_user: str,
        evidence_text: str,
        boundaries: ContextBoundaries,
        limits: ContextLimits,
    ) -> ContextProjection:
        """Partition history and return ordered ``history_ctx``/``model_ctx``."""

        summary_upto = boundaries.summary_upto_msg_id
        layer1_from = boundaries.layer1_from_msg_id
        layer2_source: list[ContextMessage] = []
        layer1_source: list[ContextMessage] = []
        for message in messages:
            value = self._numeric_id(message.id)
            if summary_upto is not None and value is not None and value <= summary_upto:
                continue
            # With no layer-1 anchor (the legacy/no-summary case), all
            # uncaptured messages belong to the recent raw sliding window.
            if layer1_from is not None and value is not None and (
                summary_upto is None or value > summary_upto
            ) and value <= layer1_from:
                layer2_source.append(message)
            else:
                layer1_source.append(message)

        layer2 = self._layer2(layer2_source, limits.layer2_tokens)
        layer1 = self._layer1(layer1_source, limits.layer1_tokens)
        current = HumanMessage(content=current_user)

        summary_text = "\n".join(
            content for content in (self._summary_content(item) for item in summaries) if content
        )
        projection_parts: list[str] = []
        if summary_text:
            projection_parts.append(f"历史摘要：\n{summary_text}")
        if evidence_text:
            projection_parts.append(f"检索证据：\n{evidence_text}")
        injected = (
            HumanMessage(
                content="\n\n".join(projection_parts),
                additional_kwargs={"context_projection": True},
            )
            if projection_parts
            else None
        )

        # History is intentionally free of raw tool results and retrieval
        # evidence; it is used by query understanding and observability.
        history_summary = HumanMessage(content=f"历史摘要：\n{summary_text}") if summary_text else None
        history_layer2 = [message for message in layer2 if not isinstance(message, ToolMessage)]
        history_layer1 = [message for message in layer1 if not isinstance(message, ToolMessage)]
        history_ctx = [item for item in [history_summary] if item is not None]
        history_ctx.extend(history_layer2)
        history_ctx.extend(history_layer1)
        model_ctx: list[BaseMessage] = [system_message]
        model_ctx.extend(layer2)
        model_ctx.extend(layer1)
        model_ctx.append(current)
        if injected is not None:
            model_ctx.append(injected)

        return ContextProjection(
            history_ctx=history_ctx,
            model_ctx=model_ctx,
            layer1_from_msg_id=layer1_from,
            summary_upto_msg_id=summary_upto,
            history_tokens=self.estimator.estimate_messages(history_layer2 + history_layer1),
            layer1_tokens=self.estimator.estimate_messages(layer1),
            layer2_tokens=self.estimator.estimate_messages(layer2),
        )
