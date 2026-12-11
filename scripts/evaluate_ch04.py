"""Run the fixed-stack ch04 four-strategy labeled evaluation."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_openai import ChatOpenAI

from app.config import settings
from app.database import AsyncSessionLocal, engine
from app.evaluation.faithfulness import FaithfulnessJudge
from app.evaluation.reporting import write_report
from app.evaluation.runner import EvaluationRunner, load_dataset
from app.evaluation.schemas import ModelNames
from app.knowledge.query_understanding import QueryUnderstandingService
from app.knowledge.runtime_client import KnowledgeRuntimeClient
from app.repositories.faith_case_repo import FaithCaseRepository
from app.repositories.eval_run_repo import EvalRunRepository
from knowledge_runtime.config import RuntimeSettings


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--persist",
        action="store_true",
        help="persist a completed report in eval_runs after artifacts are written",
    )
    return parser.parse_args(argv)


def _chat_model(*, max_tokens: int) -> ChatOpenAI:
    return ChatOpenAI(
        model=settings.model_name,
        temperature=0,
        max_tokens=max_tokens,
        streaming=False,
        base_url=settings.openai_api_base,
        api_key=settings.openai_api_key,
    )


async def _run(args: argparse.Namespace) -> dict:
    try:
        cases, dataset_sha256 = load_dataset(args.dataset)
        runtime_settings = RuntimeSettings()
        model_names = ModelNames(
            embedding=runtime_settings.bge_model_name,
            reranker=runtime_settings.reranker_model_name,
            llm=settings.model_name,
            judge=settings.model_name,
        )

        async with KnowledgeRuntimeClient(
            settings.knowledge_runtime_url,
            settings.knowledge_runtime_timeout_seconds,
        ) as runtime:
            async with AsyncSessionLocal() as session:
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
                        dataset_path=args.dataset.as_posix(),
                        dataset_sha256=dataset_sha256,
                        models=model_names,
                    )
                    written = write_report(report, args.output)
                    eval_run_id = None
                    if getattr(args, "persist", False):
                        metrics = {
                            "calibration": report.calibration.model_dump(mode="json"),
                            "strategies": {
                                strategy: aggregate.model_dump(mode="json")
                                for strategy, aggregate in report.strategies.items()
                            },
                        }
                        row = await EvalRunRepository(session).record(
                            "手动", len(cases), metrics
                        )
                        eval_run_id = row.id
                    await session.commit()
                except Exception:
                    await session.rollback()
                    raise
        return {
            "status": "ok",
            "json_report": written.json_path,
            "markdown_report": written.markdown_path,
            "eval_run_id": eval_run_id,
            "threshold": report.calibration.threshold,
            "overall": {
                strategy: aggregate.overall.model_dump(mode="json")
                for strategy, aggregate in report.strategies.items()
            },
        }
    finally:
        await engine.dispose()


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = asyncio.run(_run(args))
    except Exception as exc:
        print(
            json.dumps(
                {"status": "error", "error_class": type(exc).__name__}
            ),
            file=sys.stderr,
        )
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
