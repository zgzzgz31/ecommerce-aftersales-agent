"""Single-turn query normalization and safe retrieval-filter selection."""

from __future__ import annotations

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict

from app.config import settings
from app.knowledge.schemas import (
    KnowledgeFilterValues,
    QueryUnderstanding,
)
from app.prompts.query_understanding_prompt import (
    get_query_understanding_system_prompt,
)
from knowledge_runtime.schemas import KnowledgeFilter


_FENCED_JSON = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


class _RawQueryUnderstandingResponse(BaseModel):
    """Untrusted JSON contract returned by the model before normalization."""

    model_config = ConfigDict(extra="forbid", strict=True)

    canonical_query: str
    synonyms: list[str]
    category_filter: str | None
    content_type_filter: str | None
    is_key_clause_filter: bool | None


class QueryUnderstandingError(RuntimeError):
    """Query normalization failed in a caller that requires fail-fast behavior."""


def _normalize_space(value: str) -> str:
    return " ".join(value.split())


def _response_text(response) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    text = getattr(response, "text", None)
    if isinstance(text, str):
        return text
    raise TypeError("query understanding response is not text")


def _parse_json_object(text: str) -> _RawQueryUnderstandingResponse:
    match = _FENCED_JSON.match(text)
    payload = match.group(1) if match else text
    parsed = json.loads(payload)
    if not isinstance(parsed, dict):
        raise ValueError("query understanding must return one JSON object")
    return _RawQueryUnderstandingResponse.model_validate(parsed)


class QueryUnderstandingService:
    def __init__(self, model=None, *, fail_on_error: bool = False):
        self.model = model or ChatOpenAI(
            model=settings.model_name,
            temperature=0.0,
            base_url=settings.openai_api_base,
            api_key=settings.openai_api_key,
        )
        self.fail_on_error = fail_on_error

    async def understand(
        self, raw_query: str, allowed: KnowledgeFilterValues
    ) -> QueryUnderstanding:
        fallback_query = _normalize_space(raw_query)
        fallback = QueryUnderstanding(canonical_query=fallback_query)
        try:
            messages = [
                SystemMessage(
                    content=get_query_understanding_system_prompt(
                        allowed.categories, allowed.content_types
                    )
                ),
                HumanMessage(content=f"当前用户原话：\n{raw_query}"),
            ]
            data = _parse_json_object(_response_text(await self.model.ainvoke(messages)))
            canonical = _normalize_space(data.canonical_query)
            if not canonical:
                raise ValueError("canonical query is empty")

            synonyms: list[str] = []
            excluded = {canonical, fallback_query}
            for value in data.synonyms:
                normalized = _normalize_space(value)
                if normalized and normalized not in excluded and normalized not in synonyms:
                    synonyms.append(normalized)
                if len(synonyms) == 3:
                    break

            category = data.category_filter
            if category not in allowed.categories:
                category = None
            content_type = data.content_type_filter
            if content_type not in allowed.content_types:
                content_type = None
            is_key_clause = data.is_key_clause_filter

            return QueryUnderstanding(
                canonical_query=canonical,
                synonyms=tuple(synonyms),
                filters=KnowledgeFilter(
                    category=category,
                    content_type=content_type,
                    is_key_clause=is_key_clause,
                ),
            )
        except Exception as exc:
            if self.fail_on_error:
                raise QueryUnderstandingError(
                    "query understanding failed"
                ) from exc
            return fallback
