"""Intent-gated retrieval query expansion."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app.config import settings
from app.prompts.query_expansion_prompt import QUERY_EXPANSION_SYSTEM_PROMPT
from app.workflow.state import Intent

_FENCE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class QueryExpansionResult:
    queries: tuple[str, ...]


def _normalize(value: str) -> str:
    return " ".join(value.split())


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate key")
        result[key] = value
    return result


class QueryExpansionService:
    def __init__(self, model=None):
        self.model = model or ChatOpenAI(
            model=settings.model_name,
            temperature=0,
            base_url=settings.openai_api_base,
            api_key=settings.openai_api_key,
        )

    async def expand(self, query: str, intent: Intent) -> QueryExpansionResult:
        fallback = _normalize(query)
        if intent not in {"refund_return", "after_sales"}:
            return QueryExpansionResult((fallback,))
        try:
            response = await self.model.ainvoke([
                SystemMessage(content=QUERY_EXPANSION_SYSTEM_PROMPT),
                HumanMessage(content=query),
            ])
            content = getattr(response, "content", response)
            if not isinstance(content, str):
                raise ValueError("non-text response")
            match = _FENCE.fullmatch(content)
            payload = match.group(1) if match else content
            data = json.loads(payload, object_pairs_hook=_pairs)
            if set(data) != {"queries"} or not isinstance(data["queries"], list):
                raise ValueError("invalid fields")
            values = []
            for item in data["queries"]:
                if not isinstance(item, str):
                    raise ValueError("non-string query")
                value = _normalize(item)
                if value and value not in values:
                    values.append(value)
            return QueryExpansionResult(tuple(values[:3]) or (fallback,))
        except Exception:
            return QueryExpansionResult((fallback,))
