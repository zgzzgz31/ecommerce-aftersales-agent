"""Structured reusable-knowledge extraction from redacted dialogues."""

from __future__ import annotations

import json

from langchain_openai import ChatOpenAI

from app.config import settings
from app.knowledge.privacy import contains_pii, redact_pii
from app.knowledge.schemas import DialogueTranscript, ExtractedQa, ExtractionBatch
from app.prompts.knowledge_extraction_prompt import get_knowledge_extraction_prompt


class ExtractionConfigurationError(RuntimeError):
    """Raised when dialogue extraction is configured with a non-fixed model."""


class DialogueKnowledgeExtractor:
    def __init__(self, model: ChatOpenAI | None = None):
        if settings.extraction_model != "deepseek-flash":
            raise ExtractionConfigurationError(
                "dialogue extraction requires extraction_model='deepseek-flash'"
            )
        if model is not None:
            model_name = getattr(model, "model_name", None)
            base_url = getattr(model, "openai_api_base", None) or getattr(
                model, "base_url", None
            )
            if model_name != "deepseek-flash" or base_url is None:
                raise ExtractionConfigurationError(
                    "injected dialogue model must be verifiable as deepseek-flash "
                    "at the configured base URL"
                )
            if str(base_url).rstrip("/") != settings.openai_api_base.rstrip("/"):
                raise ExtractionConfigurationError(
                    "injected dialogue model must be verifiable as deepseek-flash "
                    "at the configured base URL"
                )
        base = model or ChatOpenAI(
            model=settings.extraction_model,
            temperature=0.0,
            base_url=settings.openai_api_base,
            api_key=settings.openai_api_key,
        )
        self.chain = get_knowledge_extraction_prompt() | base.with_structured_output(
            ExtractionBatch, method="json_mode"
        )

    async def extract(self, transcripts: list[DialogueTranscript]) -> list[ExtractedQa]:
        payload = [
            {
                "source_ref": transcript.source_ref,
                "turns": [
                    {
                        "question": redact_pii(turn.question),
                        "answer": redact_pii(turn.answer),
                    }
                    for turn in transcript.turns
                ],
            }
            for transcript in transcripts
        ]
        result = await self.chain.ainvoke(
            {"dialogues_json": json.dumps(payload, ensure_ascii=False)}
        )
        allowed_refs = {transcript.source_ref for transcript in transcripts}
        return [
            item
            for item in result.items
            if item.source_ref in allowed_refs and not contains_pii(item.model_dump_json())
        ]
