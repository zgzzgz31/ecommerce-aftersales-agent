"""CLI recovery, privacy, audit, and source-selection regressions."""

import logging
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.knowledge.schemas import CanonicalQa
from app.models.db_models import KnowledgeChunk, QaExtractionStaging
from app.repositories.knowledge_job_repo import KnowledgeJobRepository
from scripts import knowledge_cli as cli


@pytest_asyncio.fixture
async def session_factory(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(cli, "AsyncSessionLocal", factory)
    yield factory
    await engine.dispose()


class Runtime:
    def __init__(self, *_args):
        self.vectors = {}
        self.reset_count = 0

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        pass

    async def embed(self, texts):
        return SimpleNamespace(vectors=[[1.0, 0.0] for _ in texts])

    async def upsert(self, items):
        self.vectors.update({item.id: item.text for item in items})
        return [item.id for item in items]

    async def reset(self):
        self.vectors.clear()
        self.reset_count += 1


async def seed_done_rows(session_factory, count: int) -> list[int]:
    async with session_factory.begin() as session:
        rows = [
            KnowledgeChunk(
                category="returns",
                questions=f"question-{index}",
                answer=f"answer-{index}",
                vector_id=str(index + 1),
                vectorize_status="done",
            )
            for index in range(count)
        ]
        session.add_all(rows)
        await session.flush()
        return [row.id for row in rows]


@pytest.mark.asyncio
async def test_reindex_marks_all_done_rows_pending_before_upsert(
    session_factory, monkeypatch
):
    ids = await seed_done_rows(session_factory, count=3)
    runtime = Runtime()
    runtime.vectors[999] = "stale"
    monkeypatch.setattr(cli, "KnowledgeRuntimeClient", lambda *_args: runtime)

    counts = await cli.run_reindex()

    assert counts.done_count == 3
    assert list(runtime.vectors) == ids
    assert runtime.reset_count == 1
    async with session_factory() as session:
        rows = list(
            (
                await session.scalars(
                    select(KnowledgeChunk).order_by(KnowledgeChunk.id)
                )
            ).all()
        )
    assert [(row.vectorize_status, row.vector_id) for row in rows] == [
        ("done", str(chunk_id)) for chunk_id in ids
    ]


@pytest.mark.asyncio
async def test_reindex_counts_done_and_preexisting_pending_rows(
    session_factory, monkeypatch
):
    done_ids = await seed_done_rows(session_factory, count=3)
    async with session_factory.begin() as session:
        pending_rows = [
            KnowledgeChunk(
                category="shipping",
                questions=f"pending-question-{index}",
                answer=f"pending-answer-{index}",
            )
            for index in range(2)
        ]
        session.add_all(pending_rows)
        await session.flush()
        pending_ids = [row.id for row in pending_rows]
    runtime = Runtime()
    monkeypatch.setattr(cli, "KnowledgeRuntimeClient", lambda *_args: runtime)

    counts = await cli.run_reindex()

    assert counts == cli.JobCounts(
        input_count=5,
        success_count=5,
        discard_count=0,
        pending_count=0,
        done_count=5,
    )
    assert list(runtime.vectors) == done_ids + pending_ids


@pytest.mark.asyncio
async def test_reindex_recovers_after_post_upsert_crash(session_factory, monkeypatch):
    ids = await seed_done_rows(session_factory, count=2)
    runtime = Runtime()
    monkeypatch.setattr(cli, "KnowledgeRuntimeClient", lambda *_args: runtime)

    def crash(_ids):
        raise RuntimeError("injected post-upsert crash")

    with pytest.raises(RuntimeError, match="injected post-upsert crash"):
        await cli.run_reindex(after_upsert_hook=crash)

    async with session_factory() as session:
        rows = list(
            (
                await session.scalars(
                    select(KnowledgeChunk).order_by(KnowledgeChunk.id)
                )
            ).all()
        )
    assert [(row.vectorize_status, row.vector_id) for row in rows] == [
        ("pending", None),
        ("pending", None),
    ]

    counts = await cli.run_vectorize()

    assert counts.done_count == 2
    assert list(runtime.vectors) == ids


def test_parser_lists_reindex_command():
    parser = cli.build_parser()

    assert parser.parse_args(["reindex-knowledge"]).command == "reindex-knowledge"


@pytest.mark.asyncio
async def test_mine_rerun_recovers_old_extracted_rows_after_checkpoint(session_factory, monkeypatch):
    """Filtering dedupe by the newest batch strands extraction committed before a failure."""
    async with session_factory.begin() as session:
        session.add(QaExtractionStaging(batch_no="prior-failed-batch", source_ref="1",
                    category="returns", question="When?", answer="Seven days."))
        await KnowledgeJobRepository(session).upsert(
            "mine-dialogues", "1", cursor_value=2, source_version=None
        )

    class Merger:
        async def merge(self, items):
            return CanonicalQa(conflict=False, category="returns", questions=["When?"], answer="Seven days.")

    monkeypatch.setattr(cli, "DialogueKnowledgeExtractor", lambda: object())
    monkeypatch.setattr(cli, "DialogueCanonicalMerger", Merger)
    monkeypatch.setattr(cli, "KnowledgeRuntimeClient", Runtime)
    stats = await cli.run_mine()
    async with session_factory() as session:
        assert await session.scalar(select(QaExtractionStaging.status)) == "kept"
        assert (await session.scalar(select(KnowledgeChunk))).answer == "Seven days."
        assert (await KnowledgeJobRepository(session).get("mine-dialogues", "1")).cursor_value == 2
    assert stats.success_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["ingest-docs", "build-knowledge"])
async def test_failure_logs_never_include_exception_payload_or_chain(monkeypatch, caplog, capsys, command):
    """logger.exception discloses model-response PII through exception text and causes."""
    async def fail():
        try:
            raise ValueError("buyer@example.com")
        except ValueError as cause:
            raise RuntimeError("13800138000") from cause

    monkeypatch.setattr(cli, "run_ingest", fail)
    with caplog.at_level(logging.INFO):
        assert await cli.dispatch(command) == 1
    output = caplog.text + capsys.readouterr().out
    assert "buyer@example.com" not in output
    assert "13800138000" not in output
    assert "RuntimeError" in output or "BuildStageError" in output
    assert "ingest-docs" in output
    assert all(record.exc_info is None for record in caplog.records)


@pytest.mark.asyncio
async def test_failure_stage_does_not_trust_external_exception_attributes(monkeypatch, capsys):
    """Copying arbitrary exception.stage into telemetry bypasses sanitized failure logging."""
    async def fail():
        error = RuntimeError("private payload")
        error.stage = "buyer@example.com"
        raise error

    monkeypatch.setattr(cli, "run_ingest", fail)
    assert await cli.dispatch("ingest-docs") == 1
    assert "buyer@example.com" not in capsys.readouterr().out


@pytest.mark.asyncio
async def test_cli_acceptance_crash_occurs_between_runtime_and_mysql(session_factory, monkeypatch):
    """Ignoring the acceptance switch or crashing too late falsely demonstrates recovery."""
    async with session_factory.begin() as session:
        row = KnowledgeChunk(category="returns", questions="When?", answer="Seven days.")
        session.add(row)
        await session.flush()
        chunk_id = row.id
    runtime = Runtime()
    monkeypatch.setattr(cli, "KnowledgeRuntimeClient", lambda *_args: runtime)
    monkeypatch.setenv("KNOWLEDGE_FAIL_AFTER_UPSERT", "1")
    assert await cli.dispatch("vectorize-pending") == 1
    assert list(runtime.vectors) == [chunk_id]
    async with session_factory() as session:
        row = await session.get(KnowledgeChunk, chunk_id)
        assert (row.vectorize_status, row.vector_id) == ("pending", None)
    monkeypatch.delenv("KNOWLEDGE_FAIL_AFTER_UPSERT")
    assert await cli.dispatch("vectorize-pending") == 0
    async with session_factory() as session:
        row = await session.get(KnowledgeChunk, chunk_id)
        assert (row.vectorize_status, row.vector_id) == ("done", str(chunk_id))
    assert list(runtime.vectors) == [chunk_id]


@pytest.mark.asyncio
async def test_reindex_cli_honors_post_upsert_acceptance_switch(
    session_factory, monkeypatch
):
    ids = await seed_done_rows(session_factory, count=2)
    runtime = Runtime()
    monkeypatch.setattr(cli, "KnowledgeRuntimeClient", lambda *_args: runtime)
    monkeypatch.setenv("KNOWLEDGE_FAIL_AFTER_UPSERT", "1")

    assert await cli.dispatch("reindex-knowledge") == 1

    async with session_factory() as session:
        pending = list(
            (
                await session.scalars(
                    select(KnowledgeChunk.id)
                    .where(KnowledgeChunk.vectorize_status == "pending")
                    .order_by(KnowledgeChunk.id)
                )
            ).all()
        )
    assert pending == ids
    assert list(runtime.vectors) == ids


@pytest.mark.asyncio
async def test_discovery_excludes_operator_readmes_at_every_depth(session_factory, monkeypatch, tmp_path):
    """Unfiltered recursive discovery publishes operator README documentation as knowledge."""
    (tmp_path / "policies").mkdir()
    for relative in ("README.md", "policies/readme.md", "policies/returns.md"):
        (tmp_path / relative).write_text("---\ncontent_type: policy\n---\n# Returns\n\nSeven days.\n", encoding="utf-8")
    monkeypatch.setattr(cli, "_source_root", lambda: tmp_path)
    result = await cli.run_ingest()
    assert result.input_count == 1
    async with session_factory() as session:
        rows = list((await session.scalars(select(KnowledgeChunk))).all())
    assert len(rows) == 1
    assert rows[0].section_path == "policies/returns.md > Returns"


def test_standalone_cli_exposes_info_audit_fields(tmp_path):
    """Missing standalone INFO configuration hides dedupe decisions and their safe IDs."""
    (tmp_path / "policy.md").write_text("# Policy\n", encoding="utf-8")
    script = """
import logging, runpy, sys
from app.config import settings
from app.knowledge import document_ingestion
settings.knowledge_source_dir = sys.argv[1]
class Ingestor:
    def __init__(self, *args): pass
    async def ingest_file(self, source):
        logging.getLogger('app.knowledge.deduplication').info(
            'knowledge_dedupe_decision', extra={'staging_ids': [19], 'reason': 'created_canonical'})
        return document_ingestion.IngestResult(status='inserted', chunks=1)
document_ingestion.DocumentIngestor = Ingestor
sys.argv = ['knowledge_cli.py', 'ingest-docs']
runpy.run_module('scripts.knowledge_cli', run_name='__main__')
"""
    result = subprocess.run([sys.executable, "-c", script, str(tmp_path)],
                            cwd=Path(__file__).parents[2], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert "knowledge_dedupe_decision" in result.stderr
    assert "created_canonical" in result.stderr
    assert "19" in result.stderr
