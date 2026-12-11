"""Reference resolution and query rewriting for workflow input."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app.config import settings
from app.prompts.workflow_understanding_prompt import WORKFLOW_UNDERSTANDING_SYSTEM_PROMPT

_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)
_MARKERS = ("它", "这个", "那个", "上面说的", "刚才那个")


@dataclass(frozen=True)
class UnderstandingResult:
    resolved_message: str
    rewritten_query: str
    needs_context: bool


def _normalize(value: str) -> str:
    return " ".join(value.split())


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


def _response_text(response) -> str:
    content = getattr(response, "content", response)
    if not isinstance(content, str):
        raise ValueError("non-text response")
    return content


class UnderstandingService:
    def __init__(self, model=None):
        self.model = model or ChatOpenAI(
            model=settings.model_name,
            temperature=0,
            base_url=settings.openai_api_base,
            api_key=settings.openai_api_key,
        )

    async def understand(self, message: str, history: list[BaseMessage]) -> UnderstandingResult:
        normalized = _normalize(message)
        if not any(marker in normalized for marker in _MARKERS):
            return UnderstandingResult(message, message, False)
        relevant = [m for m in history if isinstance(m, BaseMessage) and m.type in {"human", "ai"}][-10:]
        if not relevant:
            return UnderstandingResult(normalized, normalized, False)
        history_text = "\n".join(f"{m.type}: {_normalize(str(m.content))}" for m in relevant)
        messages = [
            SystemMessage(content=WORKFLOW_UNDERSTANDING_SYSTEM_PROMPT + "\n最近对话:\n" + history_text),
            HumanMessage(content=message),
        ]
        try:
            payload = _FENCE.sub(r"\1", _response_text(await self.model.ainvoke(messages)), count=1)
            data = json.loads(payload, object_pairs_hook=_pairs)
            if set(data) != {"resolved_message", "rewritten_query", "needs_context"}:
                raise ValueError("invalid fields")
            resolved = _normalize(data["resolved_message"])
            rewritten = _normalize(data["rewritten_query"])
            if not resolved or not rewritten or not isinstance(data["needs_context"], bool):
                raise ValueError("invalid values")
            return UnderstandingResult(resolved, rewritten, data["needs_context"])
        except Exception:
            return UnderstandingResult(normalized, normalized, False)
