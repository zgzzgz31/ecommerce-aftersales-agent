"""LLM-assisted canonicalization and candidate-constrained review deduplication."""

from dataclasses import dataclass
import json
import re
import unicodedata

from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, Field

from app.config import settings
from app.knowledge.privacy import contains_pii
from app.observability.privacy import sanitize_trace_value
from app.prompts.review_normalization_prompt import get_review_normalization_prompt


class _NormalizationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    normalized_question: str = Field(min_length=1, max_length=512)
    suggested_answer: str = Field(min_length=1)
    duplicate_candidate_id: int | None = None


@dataclass(frozen=True)
class NormalizedReviewQuestion:
    normalized_question: str
    suggested_answer: str
    duplicate_candidate_id: int | None


_FIELD_ALIASES = {
    "规范问题": "normalized_question",
    "规范化问题": "normalized_question",
    "标准问题": "normalized_question",
    "示例答案": "suggested_answer",
    "建议答案": "suggested_answer",
    "重复候选ID": "duplicate_candidate_id",
    "重复候选 id": "duplicate_candidate_id",
}


# The source tree historically contained a few mojibake labels. Keep those
# aliases for already-produced responses and also accept the real UTF-8 labels.
_FIELD_ALIASES.update({
    "\u89c4\u8303\u95ee\u9898": "normalized_question",
    "\u89c4\u8303\u5316\u95ee\u9898": "normalized_question",
    "\u6807\u51c6\u95ee\u9898": "normalized_question",
    "\u793a\u4f8b\u7b54\u6848": "suggested_answer",
    "\u5efa\u8bae\u7b54\u6848": "suggested_answer",
    "\u91cd\u590d\u5019\u9009ID": "duplicate_candidate_id",
    "\u91cd\u590d\u5019\u9009 id": "duplicate_candidate_id",
})


def _coerce_model_result(result):
    """Normalize provider-specific JSON labels before strict validation."""
    if hasattr(result, "content"):
        result = result.content
    if isinstance(result, str):
        text = result.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
        result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError("normalization output must be a JSON object")
    return {
        _FIELD_ALIASES.get(str(key), str(key)): value
        for key, value in result.items()
    }


def _exact_key(value: str) -> str:
    value = unicodedata.normalize("NFKC", value).casefold()
    return "".join(character for character in value if character.isalnum())


class ReviewNormalizationService:
    def __init__(self, chain=None):
        if chain is None:
            model = ChatOpenAI(
                model=settings.extraction_model,
                temperature=settings.extraction_temperature,
                base_url=settings.openai_api_base,
                api_key=settings.openai_api_key,
            )
            # Parse the provider response locally. Some compatible OpenAI
            # endpoints return translated JSON keys even when a Pydantic
            # schema is supplied, which makes LangChain's parser fail before
            # we can apply the alias normalization above.
            chain = get_review_normalization_prompt() | model
        self.chain = chain

    async def normalize(
        self, raw_question: str, evidence: list[dict] | None = None,
        candidates: list[dict] | None = None,
    ) -> NormalizedReviewQuestion:
        candidates = candidates or []
        exact = [
            candidate for candidate in candidates
            if _exact_key(str(candidate.get("normalized_question", ""))) == _exact_key(raw_question)
        ]
        comparison_candidates = exact or candidates
        safe_question = str(sanitize_trace_value(raw_question))
        # Retrieval snapshots belong to the human reviewer, not this draft.
        # Candidate answers would also bias drafts toward existing refusals.
        safe_candidates = sanitize_trace_value([
            {"id": candidate["id"], "normalized_question": candidate.get("normalized_question", "")}
            for candidate in comparison_candidates
        ])
        result = await self.chain.ainvoke({
            "raw_question": safe_question,
            "candidates_json": json.dumps(safe_candidates, ensure_ascii=False),
        })
        output = _NormalizationOutput.model_validate(_coerce_model_result(result))
        normalized_question = output.normalized_question.strip()
        suggested_answer = output.suggested_answer.strip()
        output = _NormalizationOutput.model_validate({
            "normalized_question": normalized_question,
            "suggested_answer": suggested_answer,
            "duplicate_candidate_id": output.duplicate_candidate_id,
        })
        if contains_pii(output.model_dump_json()):
            raise ValueError("normalized review output contains private data")
        allowed_ids = {int(candidate["id"]) for candidate in comparison_candidates}
        duplicate_id = output.duplicate_candidate_id
        if duplicate_id is not None and duplicate_id not in allowed_ids:
            raise ValueError("duplicate candidate ID was not supplied")
        if exact:
            exact_ids = {int(candidate["id"]) for candidate in exact}
            if duplicate_id is None:
                raise ValueError("exact review candidate must be selected")
            if duplicate_id not in exact_ids:
                raise ValueError("model rejected exact normalized candidate")
        return NormalizedReviewQuestion(
            normalized_question=re.sub(r"\s+", " ", output.normalized_question),
            suggested_answer=output.suggested_answer,
            duplicate_candidate_id=duplicate_id,
        )
