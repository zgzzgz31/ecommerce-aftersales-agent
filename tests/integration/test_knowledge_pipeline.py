"""Integration coverage for the MySQL-authoritative knowledge pipeline."""

import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool
from pymilvus import MilvusClient

from app.database import Base
from app.knowledge.vectorization import PendingVectorizer
from app.knowledge.document_ingestion import IngestResult
from app.models.db_models import KnowledgeChunk
from knowledge_runtime.schemas import KnowledgeUpsertItem
from knowledge_runtime.service import KnowledgeRuntimeService
from knowledge_runtime.vector_store import MilvusKnowledgeStore
from scripts import knowledge_cli as cli
from scripts.evaluate_knowledge import recommend_retrieval_threshold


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


class ConstantEmbedder:
    def encode(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class RuntimeAdapter:
    def __init__(self, service):
        self.service = service
        self.upsert_calls: list[list[int]] = []

    async def upsert(self, items: list[KnowledgeUpsertItem]) -> list[int]:
        self.upsert_calls.append([item.id for item in items])
        return self.service.upsert(items)


class InjectedCrash(Exception):
    pass


@pytest.mark.asyncio
@pytest.mark.external
async def test_vector_recovery_reuses_primary_keys_in_milvus_standalone(
    session_factory,
):
    """A retry after the pre-MySQL crash must replace vectors instead of adding rows."""
    async with session_factory.begin() as session:
        rows = [
            KnowledgeChunk(category="returns", questions="question", answer=f"answer-{index}")
            for index in range(2)
        ]
        session.add_all(rows)
        await session.flush()
        ids = [row.id for row in rows]

    collection = f"test_reindex_{uuid4().hex}"
    client = MilvusClient("http://127.0.0.1:19530")
    store = MilvusKnowledgeStore(
        "http://127.0.0.1:19530", collection, 2, client=client
    )
    runtime = RuntimeAdapter(KnowledgeRuntimeService(ConstantEmbedder(), store, None))

    def crash(_ids):
        raise InjectedCrash("after Milvus upsert")

    try:
        with pytest.raises(InjectedCrash):
            await PendingVectorizer(session_factory, runtime, 2).run(after_upsert_hook=crash)
        async with session_factory() as session:
            assert list(
                (
                    await session.scalars(
                        select(KnowledgeChunk.id)
                        .where(KnowledgeChunk.vectorize_status == "pending")
                        .order_by(KnowledgeChunk.id)
                    )
                ).all()
            ) == ids

        await PendingVectorizer(session_factory, runtime, 2).run()

        assert runtime.upsert_calls == [ids, ids]
        client.flush(collection)
        rows = client.query(collection, filter="", limit=10, output_fields=["id"])
        assert sorted(row["id"] for row in rows) == ids
    finally:
        client.drop_collection(collection)
        store.close()


@pytest.mark.asyncio
async def test_build_knowledge_runs_stages_in_order(monkeypatch):
    """A build must not skip or reorder one of its independently schedulable stages."""
    calls = []
    empty_counts = cli.JobCounts(0, 0, 0, 0, 0)

    async def record(stage: str):
        calls.append(stage)
        return empty_counts

    monkeypatch.setattr(cli, "run_ingest", lambda: record("ingest"))
    monkeypatch.setattr(cli, "run_mine", lambda: record("mine"))
    monkeypatch.setattr(cli, "run_vectorize", lambda: record("vectorize"))

    assert await cli.run_build() == 0
    assert calls == ["ingest", "mine", "vectorize"]


@pytest.mark.asyncio
async def test_build_summary_aggregates_completed_stage_counts(monkeypatch, caplog):
    """Build telemetry must retain completed stage accounting for schedulers."""
    caplog.set_level(logging.INFO, logger=cli.logger.name)
    monkeypatch.setattr(
        cli,
        "run_ingest",
        AsyncMock(
            return_value=SimpleNamespace(
                input_count=1,
                success_count=1,
                discard_count=0,
                pending_count=2,
                done_count=0,
            )
        ),
    )
    monkeypatch.setattr(
        cli,
        "run_mine",
        AsyncMock(
            return_value=SimpleNamespace(
                input_count=3,
                success_count=2,
                discard_count=1,
                pending_count=3,
                done_count=0,
            )
        ),
    )
    monkeypatch.setattr(
        cli,
        "run_vectorize",
        AsyncMock(
            return_value=SimpleNamespace(
                input_count=5,
                success_count=5,
                discard_count=0,
                pending_count=0,
                done_count=5,
            )
        ),
    )

    assert await cli.run_build() == 0

    records = [
        json.loads(message)
        for message in caplog.messages
        if message.startswith("{")
    ]
    summary = next(record for record in records if record["job_name"] == "build-knowledge")
    assert {
        key: summary[key]
        for key in (
            "input_count",
            "success_count",
            "discard_count",
            "pending_count",
            "done_count",
        )
    } == {
        "input_count": 9,
        "success_count": 8,
        "discard_count": 1,
        "pending_count": 5,
        "done_count": 5,
    }


@pytest.mark.asyncio
async def test_unchanged_source_logs_as_discarded(monkeypatch, tmp_path, caplog):
    """An unchanged source must use the same discard semantics in both records."""
    caplog.set_level(logging.INFO, logger=cli.logger.name)
    (tmp_path / "unchanged.md").write_text("# Unchanged\n", encoding="utf-8")

    class UnchangedIngestor:
        def __init__(self, *_args):
            pass

        async def ingest_file(self, _source):
            return IngestResult(status="unchanged", chunks=0)

    monkeypatch.setattr(cli, "_source_root", lambda: tmp_path)
    monkeypatch.setattr(cli, "DocumentIngestor", UnchangedIngestor)

    await cli.run_ingest()

    records = [
        json.loads(message)
        for message in caplog.messages
        if message.startswith("{")
    ]
    source_record = next(record for record in records if record["source_ref"] == "unchanged.md")
    assert source_record["input_count"] == 1
    assert source_record["success_count"] == 0
    assert source_record["discard_count"] == 1


@pytest.mark.asyncio
async def test_build_failure_reports_the_failing_stage(monkeypatch, caplog):
    """A failed build must identify the concrete stage a scheduler must investigate."""
    caplog.set_level(logging.INFO, logger=cli.logger.name)
    monkeypatch.setattr(cli, "run_ingest", AsyncMock())
    monkeypatch.setattr(cli, "run_mine", AsyncMock(side_effect=RuntimeError("broken")))

    assert await cli.dispatch("build-knowledge") == 1

    records = [
        json.loads(message)
        for message in caplog.messages
        if message.startswith("{")
    ]
    assert records[-1]["failure_stage"] == "mine-dialogues"


def test_retrieval_threshold_recommends_only_observed_scores():
    """A configured value absent from retrieval results must not become a recommendation."""
    results = [
        {
            "relevant": True,
            "critical": True,
            "expected_section": "critical",
            "candidates": [("critical", 0.8)],
        },
        {
            "relevant": False,
            "critical": False,
            "expected_section": None,
            "candidates": [("irrelevant", 0.3)],
        },
    ]

    assert recommend_retrieval_threshold(results, current=0.5) == 0.8


@pytest.mark.asyncio
async def test_cli_dispatch_returns_one_on_stage_failure(monkeypatch):
    """A scheduled command must signal failure to its external scheduler."""
    monkeypatch.setattr(cli, "run_ingest", AsyncMock(side_effect=RuntimeError("broken")))

    assert await cli.dispatch("ingest-docs") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("ingest-docs", "ingest"),
        ("mine-dialogues", "mine"),
        ("vectorize-pending", "vectorize"),
    ],
)
async def test_cli_individual_command_runs_only_selected_stage(
    monkeypatch, command, expected
):
    """Selecting a stage must not run the other externally scheduled jobs."""
    calls = []
    monkeypatch.setattr(cli, "run_ingest", AsyncMock(side_effect=lambda: calls.append("ingest")))
    monkeypatch.setattr(cli, "run_mine", AsyncMock(side_effect=lambda: calls.append("mine")))
    monkeypatch.setattr(
        cli, "run_vectorize", AsyncMock(side_effect=lambda: calls.append("vectorize"))
    )

    assert await cli.dispatch(command) == 0
    assert calls == [expected]


def test_cli_job_log_records_are_operational_and_exclude_seed_pii(caplog):
    """Job telemetry must never turn seed content into scheduler-visible logs."""
    caplog.set_level(logging.INFO, logger=cli.logger.name)

    cli.log_job_record(
        job_name="ingest-docs",
        batch_no="docs",
        source_ref="after-sales/shipping.md",
        input_count=1,
        success_count=1,
        discard_count=0,
        pending_count=1,
        done_count=0,
        duration_ms=12,
    )

    records = [
        json.loads(message)
        for message in caplog.messages
        if message.startswith("{")
    ]
    assert len(records) == 1
    assert set(records[0]) == {
        "job_name",
        "batch_no",
        "source_ref",
        "input_count",
        "success_count",
        "discard_count",
        "pending_count",
        "done_count",
        "duration_ms",
        "failure_stage",
    }
    serialized = json.dumps(records, ensure_ascii=False)
    assert "13800138000" not in serialized
    assert "buyer@example.com" not in serialized
    assert "ORDER-20260917-001" not in serialized
