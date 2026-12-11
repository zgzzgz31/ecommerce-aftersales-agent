"""Protected operator routes for human review decisions."""

import json
from datetime import datetime, timezone
from uuid import uuid4
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.admin_auth import require_admin_token
from app.config import settings
from app.database import get_db
from app.models.db_models import LowConfidenceQuestion, Message, ReviewQueue
from app.observability.metrics import LangfuseMetricsClient, MetricsUnavailable
from app.observability.cost_report import CostReportService, confidence_configuration
from app.repositories.background_job_repo import BackgroundJobRepository
from app.repositories.eval_run_repo import EvalRunRepository
from app.repositories.review_queue_repo import ReviewQueueRepository
from app.services.review_service import ReviewService
from app.knowledge.retrieval import RetrievalService
from app.knowledge.query_understanding import QueryUnderstandingService
from app.knowledge.runtime_client import KnowledgeRuntimeClient


router = APIRouter(prefix="/api/admin", tags=["admin"], dependencies=[Depends(require_admin_token)])

from app.api.admin_knowledge_routes import router as knowledge_router
router.include_router(knowledge_router)
from app.api.admin_topic_routes import router as topic_router
router.include_router(topic_router)


@router.get('/cost-report')
async def get_cost_report() -> dict:
    return CostReportService().read()


@router.post('/cost-report')
async def rebuild_cost_report(from_time: datetime = Query(alias='from'), to_time: datetime = Query(alias='to')) -> dict:
    if from_time.tzinfo is None or to_time.tzinfo is None or to_time <= from_time or (to_time-from_time).days > 30:
        raise HTTPException(422, '请选择含时区且不超过 31 天的有效时间范围')
    if not all((settings.langfuse_host, settings.langfuse_public_key, settings.langfuse_secret_key)):
        raise HTTPException(503, 'Langfuse 尚未配置，原报告保留')
    client = LangfuseMetricsClient(settings.langfuse_host, settings.langfuse_public_key, settings.langfuse_secret_key,
                                  timeout_seconds=settings.langfuse_metrics_timeout_seconds)
    try:
        return await CostReportService().rebuild(client, from_time, to_time)
    except (MetricsUnavailable, OSError):
        raise HTTPException(503, '观测报告重跑失败，原报告保留，请稍后重试')


@router.get('/confidence-config')
async def get_confidence_config() -> dict:
    return confidence_configuration(settings)


@router.get("/usage")
async def get_usage(
    from_time: datetime = Query(alias="from"),
    to_time: datetime = Query(alias="to"),
) -> dict:
    if from_time.tzinfo is None or to_time.tzinfo is None:
        raise HTTPException(status_code=422, detail="Usage dates must include a timezone")
    if to_time <= from_time or (to_time - from_time).total_seconds() > 31 * 24 * 60 * 60:
        raise HTTPException(status_code=422, detail="Usage range is unsupported")
    if not settings.langfuse_host or not settings.langfuse_host.strip() or not settings.langfuse_public_key or not settings.langfuse_secret_key:
        return JSONResponse(
            status_code=503,
            content={"status": "unavailable", "error": "Langfuse usage is not configured", "items": []},
        )
    client = LangfuseMetricsClient(
        settings.langfuse_host,
        settings.langfuse_public_key,
        settings.langfuse_secret_key,
        timeout_seconds=settings.langfuse_metrics_timeout_seconds,
    )
    try:
        items = await client.aggregate_usage(from_time.astimezone(timezone.utc), to_time.astimezone(timezone.utc), detailed=True)
    except MetricsUnavailable:
        return JSONResponse(
            status_code=503,
            content={"status": "unavailable", "error": "Langfuse usage is temporarily unavailable", "items": []},
        )
    return {"status": "ok", "items": items}


class ReviewChecks(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)

    not_junk: StrictBool
    timely: StrictBool
    worth_keeping: StrictBool

    @field_validator('not_junk', 'timely', 'worth_keeping')
    @classmethod
    def require_passed(cls, value: bool) -> bool:
        if value is not True:
            raise ValueError('All three human review checks must pass')
        return value


class ApproveReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    approved_category: str = Field(min_length=1, max_length=255)
    approved_answer: str = Field(min_length=1, max_length=10000)
    review_checks: ReviewChecks

    @field_validator("approved_category", "approved_answer")
    @classmethod
    def require_nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must not be blank")
        return value.strip()


def _review_payload(row: ReviewQueue) -> dict:
    return {
        "id": row.id,
        "normalized_question": row.normalized_question,
        "ai_suggested_answer": row.ai_suggested_answer,
        "occurrence_count": row.occurrence_count,
        "review_status": row.review_status,
        "approved_category": row.approved_category,
        "approved_answer": row.approved_answer,
        "publish_status": row.publish_status,
        "created_at": row.created_at,
        "updated_at": row.updated_at,
    }


def _safe_chunks(chunks: list) -> list[dict]:
    return [
        {
            key: chunk[key]
            for key in ("chunk_id", "score", "section_path", "content_type", "question", "answer")
            if key in chunk
        }
        for chunk in chunks
        if isinstance(chunk, dict)
        and any(key in chunk for key in ("chunk_id", "score", "section_path", "content_type", "question", "answer"))
    ]


async def _evidence_payload(db: AsyncSession, row: LowConfidenceQuestion) -> dict:
    chunks = _safe_chunks(row.retrieved_chunks or [])
    status = "captured" if chunks else "not_saved"
    if not chunks and row.conversation_id is not None:
        messages = list((await db.scalars(
            select(Message)
            .where(Message.conversation_id == row.conversation_id)
            .order_by(Message.id)
        )).all())
        if row.source_message_id is not None:
            source_message = next(
                (message for message in messages if message.id == row.source_message_id), None
            )
            source_user_id = (
                source_message.id if source_message and source_message.role == "user"
                else source_message.source_user_message_id if source_message else None
            )
            user_turns = [
                index for index, message in enumerate(messages)
                if message.role == "user" and message.id == source_user_id
            ]
        else:
            user_turns = [
                index for index, message in enumerate(messages)
                if message.role == "user" and message.content.strip() == row.raw_question.strip()
            ]
        if len(user_turns) > 1:
            status = "ambiguous_history"
        elif len(user_turns) == 1:
            turn_messages = []
            for message in messages[user_turns[0] + 1:]:
                if message.role == "user":
                    break
                if message.role == "tool" and message.tool_name == "query_faq":
                    try:
                        result = json.loads(message.content)
                    except (TypeError, ValueError):
                        continue
                    evidence = result.get("evidence") if isinstance(result, dict) else None
                    if isinstance(evidence, list) and evidence:
                        turn_messages.append(evidence)
            if len(turn_messages) == 1:
                chunks = _safe_chunks(turn_messages[0])
                if chunks:
                    status = "recovered_from_history"
            elif len(turn_messages) > 1:
                status = "ambiguous_history"
    return {
        "id": row.id,
        "conversation_id": row.conversation_id,
        "created_at": row.created_at,
        "raw_question": row.raw_question,
        "source": row.source,
        "reason": row.reason,
        "retrieved_chunks": [chunk for chunk in chunks if chunk],
        "evidence_status": status,
    }


@router.get("/reviews")
async def list_reviews(
    limit: int = Query(100, ge=1, le=200),
    status: Literal['待审', '通过', '驳回', '全部'] = Query('待审'),
    db: AsyncSession = Depends(get_db),
) -> dict:
    repository = ReviewQueueRepository(db)
    rows = await repository.list_reviews(status, limit)
    return {"items": [_review_payload(row) for row in rows],
            'counts': await repository.status_counts(),
            'processing': await repository.processing_counts()}


@router.get("/reviews/{review_id}")
async def get_review(review_id: int, db: AsyncSession = Depends(get_db)) -> dict:
    repository = ReviewQueueRepository(db)
    row = await repository.get_review(review_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Review not found")
    sources = await repository.list_review_sources(review_id)
    return {
        **_review_payload(row),
        "evidence": [await _evidence_payload(db, source) for source in sources],
    }


@router.post("/reviews/{review_id}/approve")
async def approve_review(
    review_id: int,
    request: ApproveReviewRequest,
    db: AsyncSession = Depends(get_db),
) -> dict:
    result = await ReviewService(db).approve(
        review_id, request.approved_category, request.approved_answer
    )
    return {
        "review_id": result.review_id,
        "status": result.status,
        "publish_status": result.publish_status,
        "chunk_id": result.chunk_id,
    }


@router.post('/reviews/{review_id}/recheck')
async def recheck_review(review_id: int, db: AsyncSession = Depends(get_db)) -> dict:
    """Read current evidence without changing the historical snapshot or review."""
    repository = ReviewQueueRepository(db)
    row = await repository.get_review(review_id)
    if row is None:
        raise HTTPException(status_code=404, detail='Review not found')
    sources = await repository.list_review_sources(review_id)
    question = sources[-1].raw_question if sources else row.normalized_question
    async with KnowledgeRuntimeClient(settings.knowledge_runtime_url,
                                      settings.knowledge_runtime_timeout_seconds) as runtime:
        result = await RetrievalService(
            session=db, runtime=runtime, understanding=QueryUnderstandingService(),
            dense_top_k=settings.knowledge_dense_top_k,
            bm25_top_k=settings.knowledge_bm25_top_k,
            top_k=settings.knowledge_rerank_top_k,
            min_score=settings.knowledge_rerank_min_score,
        ).query(question)
    return {'review_id': review_id, 'question': question, 'status': result.status,
            'reason': result.reason,
            'checked_at': datetime.now(timezone.utc),
            'evidence': [item.model_dump(mode='json') for item in result.evidence],
            'note': '当前检索已有相关原文，先核对原文，避免重复入库。'
                    if result.status == 'ok' else
                    '知识服务暂不可用，请先恢复服务。' if result.status == 'unavailable' else
                    '当前检索证据不足；仍需核对知识原文，不能仅凭低分判定缺知识。'}


@router.post("/reviews/{review_id}/reject")
async def reject_review(review_id: int, db: AsyncSession = Depends(get_db)) -> dict:
    row = await ReviewService(db).reject(review_id)
    return {"review_id": row.id, "status": row.review_status, "publish_status": row.publish_status}


@router.post("/evaluations")
async def enqueue_evaluation(db: AsyncSession = Depends(get_db)) -> dict:
    job = await BackgroundJobRepository(db).enqueue(
        "evaluation",
        {"triggered_by": "手动"},
        f"evaluation:manual:{uuid4().hex}",
        "manual",
    )
    await db.flush()
    return {"job_id": job.id, "status": job.status}


@router.get("/evaluations")
async def list_evaluations(
    limit: int = Query(100, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
) -> dict:
    rows = await EvalRunRepository(db).list_recent(limit)
    return {
        "eval_runs": [
            {
                "id": row.id,
                "triggered_by": row.triggered_by,
                "dataset_size": row.dataset_size,
                "metrics": row.metrics,
                "created_at": row.created_at,
            }
            for row in rows
        ]
    }
