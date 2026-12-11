"""Integration coverage for the structured query_faq path."""

import json

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.knowledge.query_understanding import QueryUnderstandingService
from app.knowledge.runtime_client import KnowledgeRuntimeClient
from app.knowledge.schemas import QueryUnderstanding
from app.models.db_models import KnowledgeChunk
from app.repositories.faq_repo import FaqRepository
from app.tools.implementations.query_faq import query_faq
from knowledge_runtime.schemas import SearchHit


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        yield session
    await engine.dispose()


@pytest.mark.asyncio
async def test_query_faq_resolves_runtime_hits_against_done_knowledge(session, monkeypatch):
    done = KnowledgeChunk(
        category="returns",
        questions="Can I return an item?",
        answer="Returns are accepted within 30 days.",
        vectorize_status="done",
    )
    pending = KnowledgeChunk(
        category="returns",
        questions="Pending content",
        answer="This must not be shown.",
        vectorize_status="pending",
    )
    session.add_all([done, pending])
    await session.commit()

    async def runtime_search(_client, _request) -> list[SearchHit]:
        return [
            SearchHit(id=pending.id, score=0.99),
            SearchHit(id=done.id, score=0.90),
        ]

    async def legacy_search(*_args, **_kwargs):
        raise AssertionError("legacy FAQ path used")

    async def understand(_self, raw_query, allowed):
        return QueryUnderstanding(canonical_query=raw_query)

    monkeypatch.setattr(KnowledgeRuntimeClient, "search", runtime_search)
    monkeypatch.setattr(QueryUnderstandingService, "understand", understand)
    monkeypatch.setattr(FaqRepository, "search", legacy_search)

    result = json.loads(
        await query_faq.ainvoke({"keywords": "return item", "db": session})
    )

    assert result["status"] == "ok"
    assert result["evidence"] == [{
        "citation": 1,
        "chunk_id": done.id,
        "score": 0.90,
        "section_path": None,
        "content_type": None,
        "question": "Can I return an item?",
        "answer": "Returns are accepted within 30 days.",
    }]
