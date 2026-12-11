"""Shared immutable inputs and outputs for knowledge workflows."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from knowledge_runtime.schemas import KnowledgeFilter


class KnowledgeCandidate(BaseModel):
    model_config = ConfigDict(frozen=True)

    category: str = Field(min_length=1, max_length=255)
    questions: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    section_path: str | None = Field(default=None, max_length=512)
    content_type: str | None = Field(default=None, max_length=32)
    is_key_clause: bool = False


class DialogueTurn(BaseModel):
    user_message_ids: list[int]
    assistant_message_id: int
    question: str
    answer: str


class DialogueTranscript(BaseModel):
    source_ref: str
    turns: list[DialogueTurn]
    last_assistant_id: int


class ExtractedQa(BaseModel):
    source_ref: str = Field(min_length=1, max_length=255)
    category: str = Field(min_length=1, max_length=255)
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)


class ExtractionBatch(BaseModel):
    items: list[ExtractedQa]


class CanonicalQa(BaseModel):
    conflict: bool
    category: str = Field(min_length=1, max_length=255)
    questions: list[str]
    answer: str


class KnowledgeFilterValues(BaseModel):
    model_config = ConfigDict(frozen=True)

    categories: frozenset[str]
    content_types: frozenset[str]


class QueryUnderstanding(BaseModel):
    model_config = ConfigDict(frozen=True)

    canonical_query: str = Field(min_length=1)
    synonyms: tuple[str, ...] = ()
    filters: KnowledgeFilter = Field(default_factory=KnowledgeFilter)


class KnowledgeEvidence(BaseModel):
    model_config = ConfigDict(frozen=True)

    citation: int = Field(ge=1)
    chunk_id: int
    score: float
    section_path: str | None
    content_type: str | None
    question: str
    answer: str


class KnowledgeToolResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    status: Literal["ok", "low_confidence", "unavailable"]
    canonical_query: str
    reason: str | None = None
    evidence: list[KnowledgeEvidence] = Field(default_factory=list)


class EvidenceConfidenceFeatures(BaseModel):
    model_config = ConfigDict(frozen=True)

    rerank_top1: float | None
    effective_evidence_count: int = Field(ge=0)
    top1_top2_margin: float | None
    confident: bool
    reason: str | None


class ChunkExcerpt(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: int
    section_path: str | None
    content_type: str | None
    question: str
    answer: str


class KnowledgeChunkContext(BaseModel):
    model_config = ConfigDict(frozen=True)

    current: ChunkExcerpt
    previous: ChunkExcerpt | None
    next: ChunkExcerpt | None


class FaithCaseFailure(BaseModel):
    model_config = ConfigDict(frozen=True)

    eval_id: str = Field(min_length=1, max_length=16)
    bucket: str = Field(min_length=1, max_length=24)
    query: str = Field(min_length=1, max_length=512)
    strategy: str = Field(min_length=1, max_length=24)
    answer: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    citations: list[dict]
    judge_model: str | None = Field(max_length=64)
