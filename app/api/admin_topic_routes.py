"""Authenticated topic reporting and persistent operator actions."""

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, StrictBool
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import settings
from app.database import get_db
from app.repositories.topic_classification_repo import TopicClassificationRepository
from app.topics.client import TopicClient, TopicServiceError
from app.topics.operations import queue_batch, queue_reclassification, topic_status
from app.topics.taxonomy import load_taxonomy


router = APIRouter(tags=["admin-topics"])


def _factory(db: AsyncSession):
    return async_sessionmaker(db.bind, expire_on_commit=False)


def _client():
    return TopicClient(settings.topic_runtime_url, settings.topic_runtime_timeout_seconds)


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    force: StrictBool = False


class ReclassifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_id: str = Field(min_length=1, max_length=255)


@router.get("/topic-taxonomy")
async def get_topic_taxonomy() -> dict:
    taxonomy = load_taxonomy()
    return {"version": taxonomy.version, "sha256": taxonomy.sha256, "labels": list(taxonomy.labels)}


@router.get("/topics")
async def get_topic_status(db: AsyncSession = Depends(get_db)) -> dict:
    return await topic_status(_factory(db), _client())


@router.get("/topics/questions")
async def get_topic_questions(
    label: str = "",
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    db: AsyncSession = Depends(get_db),
) -> dict:
    if label and label not in load_taxonomy().labels:
        raise HTTPException(422, "Unknown topic label")
    return await TopicClassificationRepository(db).questions(label, limit, offset)


@router.post("/topics/jobs", status_code=202)
async def post_topic_batch(request: BatchRequest, db: AsyncSession = Depends(get_db)) -> dict:
    try:
        return {"job_id": await queue_batch(_factory(db), _client(), force=request.force), "status": "queued"}
    except TopicServiceError as error:
        raise HTTPException(503, str(error)) from None


@router.post("/topics/reclassify", status_code=202)
async def post_topic_reclassification(request: ReclassifyRequest, db: AsyncSession = Depends(get_db)) -> dict:
    try:
        return {"job_id": await queue_reclassification(_factory(db), _client(), model_id=request.model_id),
                "status": "queued"}
    except TopicServiceError as error:
        raise HTTPException(503, str(error)) from None
