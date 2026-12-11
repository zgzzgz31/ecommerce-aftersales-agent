"""Shared-query orchestration for the four ch04 retrieval strategies."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.evaluation.metrics import (
    aggregate_strategy_results,
    calibration_evidence,
)
from app.evaluation.reporting import write_report
from app.evaluation.schemas import (
    CalibrationCase,
    EvaluationCaseResult,
    EvaluationDatasetCase,
    EvaluationReport,
    FaithfulnessJudgment,
    ModelNames,
    StrategyCaseResult,
    WrittenReports,
)
from app.knowledge.generation_control import (
    KNOWLEDGE_REFUSAL,
    KnowledgeGenerationController,
    format_evidence_for_prompt,
)
from app.knowledge.retrieval import _bm25_query
from app.knowledge.schemas import (
    FaithCaseFailure,
    KnowledgeEvidence,
    KnowledgeToolResult,
    QueryUnderstanding,
)
from app.models.db_models import KnowledgeChunk
from app.prompts.chat_prompt import get_system_message
from app.repositories.knowledge_repo import KnowledgeRepository
from knowledge_runtime.schemas import KnowledgeSearchRequest, RetrievalStrategy


STRATEGIES: tuple[RetrievalStrategy, ...] = (
    "dense",
    "bm25",
    "hybrid",
    "hybrid_rerank",
)


def load_dataset(
    path: str | Path,
) -> tuple[list[EvaluationDatasetCase], str]:
    dataset_path = Path(path)
    raw = dataset_path.read_bytes()
    cases = [
        EvaluationDatasetCase.model_validate_json(line)
        for line in raw.decode("utf-8").splitlines()
        if line.strip()
    ]
    if not cases:
        raise ValueError("evaluation dataset is empty")
    case_ids = [case.case_id for case in cases]
    if len(case_ids) != len(set(case_ids)):
        raise ValueError("evaluation dataset contains duplicate case IDs")
    return cases, hashlib.sha256(raw).hexdigest()


class EvaluationInfrastructureError(RuntimeError):
    """An external dependency prevented a valid evaluation result."""


class _DiscardLowConfidence:
    async def add(self, conversation_id, raw_question, source, reason):
        return None


@dataclass(frozen=True)
class _RetrievedCase:
    case: EvaluationDatasetCase
    relevant_chunk_ids: frozenset[int]
    understood: QueryUnderstanding
    evidence: dict[RetrievalStrategy, tuple[KnowledgeEvidence, ...]]


class EvaluationRunner:
    def __init__(
        self,
        *,
        session: AsyncSession,
        runtime,
        understanding,
        self_check_model,
        answer_model,
        judge,
        faith_cases,
        dense_top_k: int,
        bm25_top_k: int,
        top_k: int,
    ):
        self.session = session
        self.runtime = runtime
        self.understanding = understanding
        self.self_check_model = self_check_model
        self.answer_model = answer_model
        self.judge = judge
        self.faith_cases = faith_cases
        self.dense_top_k = dense_top_k
        self.bm25_top_k = bm25_top_k
        self.top_k = top_k

    async def evaluate(
        self,
        cases: Sequence[EvaluationDatasetCase],
        *,
        dataset_path: str,
        dataset_sha256: str,
        models: ModelNames,
        started_at: datetime | None = None,
    ) -> EvaluationReport:
        started = started_at or datetime.now(timezone.utc)
        retrieved = [await self._retrieve_case(case) for case in cases]
        calibration = calibration_evidence(
            [
                CalibrationCase(
                    case_id=item.case.case_id,
                    answerable=item.case.answerable,
                    top_score=(
                        item.evidence["hybrid_rerank"][0].score
                        if item.evidence["hybrid_rerank"]
                        else None
                    ),
                    observed_scores=tuple(
                        evidence.score
                        for evidence in item.evidence["hybrid_rerank"]
                    ),
                    retrieved_chunk_ids=tuple(
                        evidence.chunk_id
                        for evidence in item.evidence["hybrid_rerank"]
                    ),
                    relevant_chunk_ids=item.relevant_chunk_ids,
                )
                for item in retrieved
            ]
        )

        completed_cases = [
            await self._complete_case(item, calibration.threshold, models.judge)
            for item in retrieved
        ]
        aggregates = {
            strategy: aggregate_strategy_results(
                [case.strategies[strategy] for case in completed_cases]
            )
            for strategy in STRATEGIES
        }
        completed = datetime.now(timezone.utc)
        return EvaluationReport(
            run_id=completed.strftime("%Y%m%dT%H%M%SZ"),
            started_at=started,
            completed_at=completed,
            dataset_path=dataset_path,
            dataset_sha256=dataset_sha256,
            models=models,
            calibration=calibration,
            strategies=aggregates,
            cases=tuple(completed_cases),
        )

    async def _resolve_ground_truth(
        self, case: EvaluationDatasetCase
    ) -> frozenset[int]:
        relevant: set[int] = set()
        for selector in case.ground_truth:
            statement = select(KnowledgeChunk.id).where(
                KnowledgeChunk.section_path.endswith(
                    selector.section_path_suffix, autoescape=True
                ),
                KnowledgeChunk.answer.contains(
                    selector.answer_contains, autoescape=True
                ),
            )
            matches = set(await self.session.scalars(statement))
            if case.answerable and not matches:
                raise ValueError(
                    f"{case.case_id} selector resolved to no chunks"
                )
            relevant.update(matches)
        if case.answerable and not relevant:
            raise ValueError(f"{case.case_id} resolved to no chunks")
        return frozenset(relevant)

    async def _retrieve_case(self, case: EvaluationDatasetCase) -> _RetrievedCase:
        relevant = await self._resolve_ground_truth(case)
        repository = KnowledgeRepository(self.session)
        allowed = await repository.list_filter_values()
        try:
            understood = await self.understanding.understand(case.query, allowed)
        except Exception as exc:
            raise EvaluationInfrastructureError(
                "query understanding failed"
            ) from exc
        evidence_by_strategy: dict[
            RetrievalStrategy, tuple[KnowledgeEvidence, ...]
        ] = {}
        for strategy in STRATEGIES:
            request = KnowledgeSearchRequest(
                dense_query=understood.canonical_query,
                bm25_query=_bm25_query(
                    case.query,
                    understood.canonical_query,
                    understood.synonyms,
                ),
                strategy=strategy,
                filters=understood.filters,
                dense_limit=self.dense_top_k,
                bm25_limit=self.bm25_top_k,
                limit=self.top_k,
            )
            try:
                hits = await self.runtime.search(request)
            except Exception as exc:
                raise EvaluationInfrastructureError(
                    "runtime search failed"
                ) from exc
            rows = await repository.get_done_by_ids([hit.id for hit in hits])
            evidence_by_strategy[strategy] = tuple(
                KnowledgeEvidence(
                    citation=citation,
                    chunk_id=hit.id,
                    score=hit.score,
                    section_path=rows[hit.id].section_path,
                    content_type=rows[hit.id].content_type,
                    question=rows[hit.id].questions,
                    answer=rows[hit.id].answer,
                )
                for citation, hit in enumerate(
                    (hit for hit in hits if hit.id in rows), start=1
                )
            )
        return _RetrievedCase(
            case=case,
            relevant_chunk_ids=relevant,
            understood=understood,
            evidence=evidence_by_strategy,
        )

    async def _complete_case(
        self, item: _RetrievedCase, threshold: float, judge_model: str
    ) -> EvaluationCaseResult:
        strategy_results = {}
        for strategy in STRATEGIES:
            evidence = item.evidence[strategy]
            if not evidence:
                tool_result = KnowledgeToolResult(
                    status="low_confidence",
                    canonical_query=item.understood.canonical_query,
                    reason="no_candidates",
                )
            elif strategy == "hybrid_rerank" and evidence[0].score < threshold:
                tool_result = KnowledgeToolResult(
                    status="low_confidence",
                    canonical_query=item.understood.canonical_query,
                    reason="rerank_score_below_threshold",
                )
            else:
                tool_result = KnowledgeToolResult(
                    status="ok",
                    canonical_query=item.understood.canonical_query,
                    evidence=list(evidence),
                )

            decision = await KnowledgeGenerationController(
                self.self_check_model,
                _DiscardLowConfidence(),
            ).decide(
                raw_question=item.case.query,
                conversation_id=0,
                knowledge_results=[tool_result.model_dump_json()],
            )
            if decision.reason in {
                "invalid_knowledge_tool_result",
                "self_check_invalid_response",
                "self_check_unavailable",
            }:
                raise EvaluationInfrastructureError(
                    "evidence gate failed"
                )

            refused = decision.kind != "answer"
            if refused:
                answer = decision.response or KNOWLEDGE_REFUSAL
                judged_evidence = evidence
            else:
                judged_evidence = decision.evidence
                answer = await self._generate_answer(
                    item.case.query, decision.evidence
                )
            try:
                judgment = FaithfulnessJudgment.model_validate(
                    await self.judge.judge(
                        item.case.query,
                        answer,
                        judged_evidence,
                    )
                )
            except Exception as exc:
                raise EvaluationInfrastructureError(
                    "faithfulness judge failed"
                ) from exc

            result = StrategyCaseResult(
                case_id=item.case.case_id,
                bucket=item.case.bucket,
                difficulty=item.case.difficulty,
                strategy=strategy,
                answerable=item.case.answerable,
                relevant_chunk_ids=item.relevant_chunk_ids,
                retrieved_chunk_ids=tuple(
                    evidence_item.chunk_id for evidence_item in evidence
                ),
                retrieved_scores=tuple(
                    evidence_item.score for evidence_item in evidence
                ),
                answer=answer,
                refused=refused,
                faithfulness=judgment,
                evidence=evidence,
            )
            strategy_results[strategy] = result
            if strategy == "hybrid_rerank" and not judgment.faithful:
                try:
                    await self.faith_cases.record_failure(
                        FaithCaseFailure(
                            eval_id=item.case.case_id,
                            bucket=item.case.bucket,
                            query=item.case.query,
                            strategy=strategy,
                            answer=answer,
                            reason=judgment.reason,
                            citations=[
                                value.model_dump(mode="json")
                                for value in evidence
                            ],
                            judge_model=judge_model,
                        )
                    )
                except Exception as exc:
                    raise EvaluationInfrastructureError(
                        "faithfulness persistence failed"
                    ) from exc

        return EvaluationCaseResult(
            case_id=item.case.case_id,
            bucket=item.case.bucket,
            difficulty=item.case.difficulty,
            query=item.case.query,
            answerable=item.case.answerable,
            relevant_chunk_ids=item.relevant_chunk_ids,
            strategies=strategy_results,
        )

    async def _generate_answer(
        self, raw_query: str, evidence: Sequence[KnowledgeEvidence]
    ) -> str:
        messages = [
            SystemMessage(
                content=(
                    get_system_message()
                    + "\n\n## 当前轮次知识证据\n"
                    + format_evidence_for_prompt(evidence)
                )
            ),
            HumanMessage(content=raw_query),
        ]
        try:
            response = await self.answer_model.ainvoke(messages)
            content = getattr(response, "content", response)
            if not isinstance(content, str) or not content.strip():
                raise ValueError("answer response is not non-empty text")
            return content
        except Exception as exc:
            raise EvaluationInfrastructureError("answer generation failed") from exc


async def evaluate_to_directory(
    runner: EvaluationRunner,
    cases: Sequence[EvaluationDatasetCase],
    *,
    dataset_path: str,
    dataset_sha256: str,
    models: ModelNames,
    output_dir: str | Path,
) -> tuple[EvaluationReport, WrittenReports]:
    report = await runner.evaluate(
        cases,
        dataset_path=dataset_path,
        dataset_sha256=dataset_sha256,
        models=models,
    )
    written = write_report(report, output_dir)
    return report, written
