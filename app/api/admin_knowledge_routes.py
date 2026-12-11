"""Knowledge catalog and explicit human-authored FAQ entry (admin only)."""

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_db
from app.models.db_models import KnowledgeChunk
from app.services.admin_knowledge_service import AdminKnowledgeService

router = APIRouter()


class KnowledgeInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    category: str = Field(min_length=1, max_length=255)
    questions: str = Field(min_length=1, max_length=4000)
    answer: str = Field(min_length=1, max_length=10000)

    @field_validator('category', 'questions', 'answer')
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError('must not be blank')
        return value.strip()


def knowledge_payload(row: KnowledgeChunk) -> dict:
    return {key: getattr(row, key) for key in (
        'id', 'category', 'questions', 'answer', 'section_path', 'content_type',
        'is_key_clause', 'vectorize_status', 'created_at', 'updated_at',
    )}


@router.get('/knowledge')
async def list_knowledge(q: str = Query('', max_length=512), category: str | None = Query(None, max_length=255),
                         limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0),
                         db: AsyncSession = Depends(get_db)) -> dict:
    filters = []
    if q.strip():
        filters.append(KnowledgeChunk.questions.contains(q.strip(), autoescape=True) |
                       KnowledgeChunk.answer.contains(q.strip(), autoescape=True))
    if category:
        filters.append(KnowledgeChunk.category == category)
    total = await db.scalar(select(func.count(KnowledgeChunk.id)).where(*filters))
    rows = (await db.scalars(select(KnowledgeChunk).where(*filters).order_by(
        KnowledgeChunk.id.desc()).limit(limit).offset(offset))).all()
    categories = (await db.scalars(select(KnowledgeChunk.category).distinct().order_by(KnowledgeChunk.category))).all()
    statuses = dict((await db.execute(select(KnowledgeChunk.vectorize_status, func.count()).group_by(
        KnowledgeChunk.vectorize_status))).all())
    return {'items': [knowledge_payload(row) for row in rows], 'total': total, 'limit': limit, 'offset': offset,
            'categories': categories, 'counts': {'total': sum(statuses.values()), 'done': statuses.get('done', 0), 'pending': statuses.get('pending', 0)}}


@router.get('/knowledge/{chunk_id}')
async def get_knowledge(chunk_id: int, db: AsyncSession = Depends(get_db)) -> dict:
    row = await db.get(KnowledgeChunk, chunk_id)
    if row is None:
        raise HTTPException(404, 'Knowledge chunk not found')
    return knowledge_payload(row)


@router.post('/knowledge')
async def create_knowledge(request: KnowledgeInput, db: AsyncSession = Depends(get_db)) -> dict:
    return await AdminKnowledgeService(db).create(**request.model_dump())
