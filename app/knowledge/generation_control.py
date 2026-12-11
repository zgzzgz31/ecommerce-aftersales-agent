"""Deterministic gates between knowledge retrieval and answer generation."""

import json
import logging
from typing import Literal, Protocol, Sequence

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.knowledge.schemas import KnowledgeEvidence, KnowledgeToolResult
from app.prompts.knowledge_self_check_prompt import (
    get_knowledge_self_check_system_prompt,
)


KNOWLEDGE_REFUSAL = "抱歉，现有知识库信息不足，暂时无法可靠回答这个问题。"
KNOWLEDGE_UNAVAILABLE = "抱歉，知识库服务暂时不可用，请稍后重试。"
logger = logging.getLogger(__name__)


class LowConfidenceWriter(Protocol):
    async def add(
        self,
        conversation_id: int | None,
        raw_question: str,
        source: str,
        reason: str | None,
        retrieved_chunks: list[dict] | None = None,
    ): ...


class SelfCheckResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    useful: bool
    reason: str = Field(min_length=1)


class GenerationDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["answer", "refuse", "unavailable"]
    reason: str
    evidence: tuple[KnowledgeEvidence, ...] = ()
    response: str | None = None


def place_evidence_for_prompt(
    evidence: Sequence[KnowledgeEvidence],
) -> tuple[KnowledgeEvidence, ...]:
    """Place the strongest results at prompt edges without changing citations."""
    items = tuple(evidence)
    return items[::2] + items[1::2][::-1]


def format_evidence_for_prompt(evidence: Sequence[KnowledgeEvidence]) -> str:
    blocks = []
    for item in place_evidence_for_prompt(evidence):
        blocks.append(
            "\n".join(
                [
                    f"[{item.citation}]",
                    f"章节路径：{item.section_path or '未标注'}",
                    f"内容类型：{item.content_type or '未标注'}",
                    f"问题：{item.question}",
                    f"答案：{item.answer}",
                ]
            )
        )
    return "以下是可引用的知识证据。回答事实后必须标注对应的 [n]：\n\n" + "\n\n".join(blocks)


def _self_check_payload(
    raw_question: str, evidence: Sequence[KnowledgeEvidence]
) -> str:
    return json.dumps(
        {
            "question": raw_question,
            "evidence": format_evidence_for_prompt(evidence),
        },
        ensure_ascii=False,
    )


class KnowledgeGenerationController:
    def __init__(self, self_check_model, repository: LowConfidenceWriter):
        self.self_check_model = self_check_model
        self.repository = repository

    async def _persist_low_confidence(
        self,
        conversation_id: int,
        raw_question: str,
        source: str,
        reason: str,
        evidence: Sequence[KnowledgeEvidence] = (),
    ) -> None:
        try:
            await self.repository.add(
                conversation_id=conversation_id,
                raw_question=raw_question,
                source=source,
                reason=reason,
                retrieved_chunks=[item.model_dump(mode="json") for item in evidence] or None,
            )
        except Exception:
            # Do not log the exception or input: either can contain user content.
            logger.error("low_confidence_persist_failed source=%s", source)

    async def decide(
        self,
        raw_question: str,
        conversation_id: int,
        knowledge_results: Sequence[str],
    ) -> GenerationDecision:
        parsed: list[KnowledgeToolResult] = []
        try:
            parsed = [
                KnowledgeToolResult.model_validate_json(result)
                for result in knowledge_results
            ]
        except (ValidationError, ValueError, TypeError):
            return GenerationDecision(
                kind="refuse",
                reason="invalid_knowledge_tool_result",
                response=KNOWLEDGE_REFUSAL,
            )

        unavailable = next(
            (result for result in parsed if result.status == "unavailable"), None
        )
        if unavailable is not None:
            return GenerationDecision(
                kind="unavailable",
                reason=unavailable.reason or "knowledge_runtime_unavailable",
                response=KNOWLEDGE_UNAVAILABLE,
            )

        low_confidence = next(
            (result for result in parsed if result.status == "low_confidence"), None
        )
        if low_confidence is not None:
            reason = low_confidence.reason or "retrieval_low_confidence"
            await self._persist_low_confidence(
                conversation_id,
                raw_question,
                "retrieval_low_conf",
                reason,
                low_confidence.evidence,
            )
            return GenerationDecision(
                kind="refuse",
                reason=reason,
                response=KNOWLEDGE_REFUSAL,
            )

        evidence: list[KnowledgeEvidence] = []
        seen_chunk_ids: set[int] = set()
        for result in parsed:
            for item in result.evidence:
                if item.chunk_id in seen_chunk_ids:
                    continue
                seen_chunk_ids.add(item.chunk_id)
                evidence.append(
                    item.model_copy(update={"citation": len(evidence) + 1})
                )
                if len(evidence) == 10:
                    break
            if len(evidence) == 10:
                break

        if not evidence:
            return GenerationDecision(
                kind="refuse",
                reason="no_knowledge_evidence",
                response=KNOWLEDGE_REFUSAL,
            )

        try:
            response = await self.self_check_model.ainvoke(
                [
                    SystemMessage(content=get_knowledge_self_check_system_prompt()),
                    HumanMessage(content=_self_check_payload(raw_question, evidence)),
                ]
            )
            if not isinstance(response.content, str):
                raise ValueError("self-check content is not text")
            self_check = SelfCheckResult.model_validate_json(response.content)
        except (ValidationError, ValueError, TypeError, json.JSONDecodeError):
            return GenerationDecision(
                kind="refuse",
                reason="self_check_invalid_response",
                response=KNOWLEDGE_REFUSAL,
            )
        except Exception:
            return GenerationDecision(
                kind="refuse",
                reason="self_check_unavailable",
                response=KNOWLEDGE_REFUSAL,
            )

        if not self_check.useful:
            await self._persist_low_confidence(
                conversation_id,
                raw_question,
                "self_check",
                self_check.reason,
                evidence,
            )
            return GenerationDecision(
                kind="refuse",
                reason=self_check.reason,
                response=KNOWLEDGE_REFUSAL,
            )

        return GenerationDecision(
            kind="answer",
            reason=self_check.reason,
            evidence=tuple(evidence),
        )
