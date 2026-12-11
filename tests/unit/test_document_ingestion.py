"""Transactional document ingestion tests."""

import hashlib

import pytest
import pytest_asyncio
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.knowledge.document_ingestion import DocumentIngestor, SourceVersionConflict
from app.models.db_models import KnowledgeChunk, KnowledgeJobCheckpoint
from app.repositories.knowledge_job_repo import KnowledgeJobRepository


@pytest_asyncio.fixture
async def engine():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest_asyncio.fixture
async def session_factory(engine):
    return async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


def write_policy(source_root, body: str):
    source = source_root / "policies" / "returns.md"
    source.parent.mkdir()
    source.write_text(f"# 政策\n\n{body}", encoding="utf-8")
    return source


@pytest.mark.asyncio
async def test_ingest_file_commits_chunks_links_and_hash_atomically(session_factory, tmp_path):
    source = tmp_path / "policies" / "returns.md"
    source.parent.mkdir()
    source.write_text("# 退货政策\n\n第一句。第二句。第三句。", encoding="utf-8")

    result = await DocumentIngestor(session_factory, tmp_path, 8, 4, 100).ingest_file(source)

    assert result.status == "inserted"
    async with session_factory() as session:
        rows = (await session.execute(select(KnowledgeChunk).order_by(KnowledgeChunk.id))).scalars().all()
        checkpoint = await session.get(KnowledgeJobCheckpoint, ("ingest-docs", "policies/returns.md"))
    assert len(rows) >= 2
    assert rows[0].next_chunk_id == rows[1].id
    assert rows[1].prev_chunk_id == rows[0].id
    assert checkpoint.source_version == hashlib.sha256(source.read_bytes()).hexdigest()


@pytest.mark.asyncio
async def test_unchanged_file_skips_and_changed_file_fails(session_factory, tmp_path):
    source = write_policy(tmp_path, "原始正文。")
    ingestor = DocumentIngestor(session_factory, tmp_path, 800, 120, 1024)

    assert (await ingestor.ingest_file(source)).status == "inserted"
    assert (await ingestor.ingest_file(source)).status == "unchanged"
    source.write_text("# 政策\n\n已经变更。", encoding="utf-8")
    with pytest.raises(SourceVersionConflict, match="automatic replacement is disabled"):
        await ingestor.ingest_file(source)


@pytest.mark.asyncio
async def test_checkpoint_failure_rolls_back_inserted_chunks(session_factory, tmp_path, monkeypatch):
    source = write_policy(tmp_path, "第一句。第二句。")

    async def fail_checkpoint(*args, **kwargs):
        raise RuntimeError("checkpoint write failed")

    monkeypatch.setattr(KnowledgeJobRepository, "upsert", fail_checkpoint)

    with pytest.raises(RuntimeError, match="checkpoint write failed"):
        await DocumentIngestor(session_factory, tmp_path, 800, 120, 1024).ingest_file(source)

    async with session_factory() as session:
        assert await session.scalar(select(func.count(KnowledgeChunk.id))) == 0
        assert await session.get(
            KnowledgeJobCheckpoint, ("ingest-docs", "policies/returns.md")
        ) is None
