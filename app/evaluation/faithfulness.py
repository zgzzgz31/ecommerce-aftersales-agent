"""Deterministic, strictly validated LLM faithfulness judging."""

from __future__ import annotations

import json
from collections.abc import Sequence

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from app.evaluation.schemas import FaithfulnessJudgment
from app.knowledge.schemas import KnowledgeEvidence


class FaithfulnessJudgeError(RuntimeError):
    """The configured judge failed or returned an invalid result."""


_SYSTEM_PROMPT = """你是知识库回答忠实度裁判。只判断回答是否完全由给定证据支持。
如果回答加入证据中没有的事实、承诺或推断，faithful 必须为 false。
只返回一个 JSON 对象，严格使用这个结构：
{"faithful": true, "reason": "非空的简短理由"}
不得返回 Markdown、代码围栏或额外字段。"""


def _response_text(response) -> str:
    content = getattr(response, "content", response)
    if not isinstance(content, str):
        raise TypeError("judge response is not text")
    return content


class FaithfulnessJudge:
    def __init__(self, model):
        self.model = model

    async def judge(
        self,
        raw_query: str,
        answer: str,
        evidence: Sequence[KnowledgeEvidence],
    ) -> FaithfulnessJudgment:
        validated_evidence = tuple(
            item
            if isinstance(item, KnowledgeEvidence)
            else KnowledgeEvidence.model_validate(item)
            for item in evidence
        )
        payload = json.dumps(
            {
                "query": raw_query,
                "answer": answer,
                "evidence": [
                    item.model_dump(mode="json") for item in validated_evidence
                ],
            },
            ensure_ascii=False,
        )
        try:
            response = await self.model.ainvoke(
                [
                    SystemMessage(content=_SYSTEM_PROMPT),
                    HumanMessage(content=payload),
                ]
            )
            return FaithfulnessJudgment.model_validate_json(
                _response_text(response)
            )
        except (ValidationError, ValueError, TypeError, json.JSONDecodeError) as exc:
            raise FaithfulnessJudgeError(
                "faithfulness judge returned an invalid result"
            ) from exc
        except Exception as exc:
            raise FaithfulnessJudgeError("faithfulness judge call failed") from exc
