"""Worker-callable orchestration for persisted ch04 evaluation rounds."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

from langchain_openai import ChatOpenAI

from app.config import settings
from app.database import AsyncSessionLocal
from app.evaluation.faithfulness import FaithfulnessJudge
from app.evaluation.reporting import write_report
from app.evaluation.runner import EvaluationReport, EvaluationRunner, load_dataset
from app.evaluation.schemas import ModelNames
from app.knowledge.query_understanding import QueryUnderstandingService
from app.knowledge.runtime_client import KnowledgeRuntimeClient
from app.repositories.eval_run_repo import EvalRunRepository
from app.repositories.faith_case_repo import FaithCaseRepository
from knowledge_runtime.config import RuntimeSettings


SCHEDULED_TRIGGER = "定时"
MANUAL_TRIGGER = "手动"


def _chat_model(*, max_tokens: int) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.model_name,
        temperature=0,
        max_tokens=max_tokens,
        streaming=False,
        base_url=settings.openai_api_base,
        api_key=settings.openai_api_key,
    )


def _triggered_by(payload: Mapping[str, Any] | None) -> str:
    payload = payload or {}
    value = payload.get("triggered_by") or payload.get("trigger_source") or SCHEDULED_TRIGGER
    if value in {"manual", MANUAL_TRIGGER}:
        return MANUAL_TRIGGER
    if value in {"scheduled", SCHEDULED_TRIGGER}:
        return SCHEDULED_TRIGGER
    raise ValueError("invalid evaluation trigger")


def _metrics(report: EvaluationReport) -> dict[str, Any]:
    return {
        "calibration": report.calibration.model_dump(mode="json"),
        "strategies": {
            strategy: aggregate.model_dump(mode="json")
            for strategy, aggregate in report.strategies.items()
        },
    }


class EvaluationJobService:
    """Execute one complete evaluation and record it after report generation.

    ``evaluator`` is an optional async factory used by tests and deployments that
    provide a preconfigured runner. It receives the payload and returns either an
    ``EvaluationReport`` or ``(report, dataset_size, metrics)``.
    """

    def __init__(
        self,
        session_factory=None,
        *,
        dataset_path: str | Path | None = None,
        output_dir: str | Path | None = None,
        evaluator: Callable[[dict], Awaitable[Any]] | None = None,
    ):
        self.session_factory = session_factory or AsyncSessionLocal
        self.dataset_path = Path(dataset_path or settings.evaluation_dataset_path)
        self.output_dir = Path(output_dir or settings.evaluation_output_dir)
        self.evaluator = evaluator

    async def run(self, payload: dict | None = None) -> dict[str, Any]:
        payload = dict(payload or {})
        triggered_by = _triggered_by(payload)
        if self.evaluator is not None:
            result = await self.evaluator(payload)
            report = result[0] if isinstance(result, tuple) else result
            dataset_size = result[1] if isinstance(result, tuple) and len(result) > 1 else len(getattr(report, "cases", ()))
            metrics = result[2] if isinstance(result, tuple) and len(result) > 2 else _metrics(report)
            if report is None or not isinstance(metrics, Mapping):
                raise ValueError("evaluation did not return a complete report")
            async with self.session_factory.begin() as session:
                row = await EvalRunRepository(session).record(triggered_by, dataset_size, metrics)
            return {"eval_run_id": row.id, "dataset_size": dataset_size, "metrics": dict(metrics)}

        cases, dataset_sha256 = load_dataset(self.dataset_path)
        runtime_settings = RuntimeSettings()
        models = ModelNames(
            embedding=runtime_settings.bge_model_name,
            reranker=runtime_settings.reranker_model_name,
            llm=settings.model_name,
            judge=settings.model_name,
        )
        async with KnowledgeRuntimeClient(
            settings.knowledge_runtime_url,
            settings.knowledge_runtime_timeout_seconds,
        ) as runtime:
            async with self.session_factory() as session:
                runner = EvaluationRunner(
                    session=session,
                    runtime=runtime,
                    understanding=QueryUnderstandingService(fail_on_error=True),
                    self_check_model=_chat_model(max_tokens=256),
                    answer_model=_chat_model(max_tokens=settings.max_tokens),
                    judge=FaithfulnessJudge(_chat_model(max_tokens=256)),
                    faith_cases=FaithCaseRepository(session),
                    dense_top_k=settings.knowledge_dense_top_k,
                    bm25_top_k=settings.knowledge_bm25_top_k,
                    top_k=settings.knowledge_rerank_top_k,
                )
                try:
                    report = await runner.evaluate(
                        cases,
                        dataset_path=self.dataset_path.as_posix(),
                        dataset_sha256=dataset_sha256,
                        models=models,
                    )
                    # Reports are artifacts of the same complete round. An
                    # evaluator exception prevents both artifacts and eval_runs.
                    write_report(report, self.output_dir)
                    metrics = _metrics(report)
                    row = await EvalRunRepository(session).record(triggered_by, len(cases), metrics)
                    await session.commit()
                except Exception:
                    await session.rollback()
                    raise
        return {"eval_run_id": row.id, "dataset_size": len(cases), "metrics": metrics}


async def run_evaluation_job(session_factory=None, payload: dict | None = None, **kwargs):
    """Small functional entry point for worker registration and tests."""

    return await EvaluationJobService(session_factory, **kwargs).run(payload)
