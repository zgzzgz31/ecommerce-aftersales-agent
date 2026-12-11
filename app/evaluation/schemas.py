"""Immutable contracts for ch04 evaluation inputs, results, and reports."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.knowledge.schemas import KnowledgeEvidence
from knowledge_runtime.schemas import RetrievalStrategy


class EvaluationModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class GroundTruthSelector(EvaluationModel):
    section_path_suffix: str = Field(min_length=1)
    answer_contains: str = Field(min_length=1)


class EvaluationDatasetCase(EvaluationModel):
    case_id: str = Field(alias="id", min_length=1, max_length=16)
    bucket: str = Field(min_length=1, max_length=24)
    difficulty: Literal["easy", "medium", "hard"]
    query: str = Field(min_length=1)
    ground_truth: tuple[GroundTruthSelector, ...]
    answerable: bool
    expected_facts: tuple[str, ...]


class FaithfulnessJudgment(EvaluationModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    faithful: bool
    reason: str = Field(min_length=1)


class CalibrationCase(EvaluationModel):
    case_id: str
    answerable: bool
    top_score: float | None
    observed_scores: tuple[float, ...] = ()
    retrieved_chunk_ids: tuple[int, ...]
    relevant_chunk_ids: frozenset[int]


class CalibrationCandidate(EvaluationModel):
    threshold: float
    answerable_recall: float
    unknown_rejection_rate: float
    eligible: bool


class CalibrationResult(EvaluationModel):
    threshold: float
    min_answerable_recall: float
    candidates: tuple[CalibrationCandidate, ...]


class StrategyCaseResult(EvaluationModel):
    case_id: str
    bucket: str
    difficulty: Literal["easy", "medium", "hard"]
    strategy: RetrievalStrategy
    answerable: bool
    relevant_chunk_ids: frozenset[int]
    retrieved_chunk_ids: tuple[int, ...]
    retrieved_scores: tuple[float, ...]
    answer: str
    refused: bool
    faithfulness: FaithfulnessJudgment
    evidence: tuple[KnowledgeEvidence, ...]


class MetricSummary(EvaluationModel):
    case_count: int = Field(ge=0)
    retrieval_case_count: int = Field(ge=0)
    answerable_case_count: int = Field(ge=0)
    unknown_case_count: int = Field(ge=0)
    recall_at_1: float | None
    recall_at_5: float | None
    recall_at_10: float | None
    mrr_at_10: float | None
    answer_coverage: float | None
    unknown_refusal_rate: float | None
    faithfulness: float | None


class StrategyAggregate(EvaluationModel):
    overall: MetricSummary
    buckets: dict[str, MetricSummary]
    difficulties: dict[str, MetricSummary]


class EvaluationCaseResult(EvaluationModel):
    case_id: str
    bucket: str
    difficulty: Literal["easy", "medium", "hard"]
    query: str
    answerable: bool
    relevant_chunk_ids: frozenset[int]
    strategies: dict[RetrievalStrategy, StrategyCaseResult]


class ModelNames(EvaluationModel):
    embedding: str
    reranker: str
    llm: str
    judge: str


class EvaluationReport(EvaluationModel):
    schema_version: Literal[1] = 1
    run_id: str
    started_at: datetime
    completed_at: datetime
    dataset_path: str
    dataset_sha256: str
    models: ModelNames
    calibration: CalibrationResult
    strategies: dict[RetrievalStrategy, StrategyAggregate]
    cases: tuple[EvaluationCaseResult, ...]


class WrittenReports(EvaluationModel):
    json_path: str
    markdown_path: str
    latest_json_path: str
    latest_markdown_path: str
