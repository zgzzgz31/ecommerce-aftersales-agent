"""Immutable value objects used by the conversation context projection."""

from dataclasses import dataclass
from typing import Literal

from langchain_core.messages import BaseMessage


ContextRole = Literal["user", "assistant", "tool"]


@dataclass(frozen=True)
class ContextMessage:
    """A persisted message or a checkpoint-only tool message.

    ``turn_index`` lets the projection keep a user/assistant turn together when
    a token limit cuts through the historical message list.
    """

    id: int | str
    role: ContextRole
    content: str
    tool_name: str | None = None
    turn_index: int = 0


@dataclass(frozen=True)
class ContextBoundaries:
    summary_upto_msg_id: int | None = None
    layer1_from_msg_id: int | None = None


@dataclass(frozen=True)
class ContextLimits:
    history_tokens: int
    layer1_tokens: int
    layer2_tokens: int


@dataclass(frozen=True)
class ContextProjection:
    history_ctx: list[BaseMessage]
    model_ctx: list[BaseMessage]
    layer1_from_msg_id: int | None
    summary_upto_msg_id: int | None
    history_tokens: int
    layer1_tokens: int
    layer2_tokens: int
