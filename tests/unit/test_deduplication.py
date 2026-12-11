"""Global dialogue QA deduplication and canonical merge behavior."""

import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest
import pytest_asyncio
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.knowledge.deduplication import (
    DialogueCanonicalMerger,
    DialogueDeduplicator,
    MergeConfigurationError,
    NormalizedQa,
    content_fingerprint,
    normalize_qa,
    semantic_groups,
)
from app.knowledge.schemas import CanonicalQa
from app.models.db_models import KnowledgeChunk, QaExtractionStaging
from app.repositories.knowledge_repo import KnowledgeRepository
from scripts import evaluate_knowledge
from scripts.evaluate_knowledge import parse_args, score_dedupe_groups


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


class ShippingRuntime:
    def __init__(self):
        self.calls: list[list[str]] = []
        self.deleted: list[list[int]] = []

    async def embed(self, texts: list[str]):
        self.calls.append(texts)
        vectors = []
        for text in texts:
            if "运费" in text or "包邮" in text:
                vectors.append([3.0, 4.0])
            else:
                vectors.append([4.0, -3.0])
        return SimpleNamespace(vectors=vectors, dimension=2)

    async def delete(self, ids: list[int]) -> int:
        self.deleted.append(ids)
        return len(ids)


class FixedMerger:
    def __init__(self, result: CanonicalQa):
        self.result = result
        self.calls: list[list[NormalizedQa]] = []

    async def merge(self, items: list[NormalizedQa]) -> CanonicalQa:
        self.calls.append(items)
        return self.result


async def add_staging(session_factory, batch_no: str, items: list[tuple[str, str, str]]):
    async with session_factory.begin() as session:
        session.add_all(
            [
                QaExtractionStaging(
                    batch_no=batch_no,
                    source_ref=f"source-{index}",
                    category=category,
                    question=question,
                    answer=answer,
                )
                for index, (category, question, answer) in enumerate(items)
            ]
        )


async def staging_statuses(session_factory) -> list[str]:
    async with session_factory() as session:
        result = await session.execute(
            select(QaExtractionStaging.status).order_by(QaExtractionStaging.id)
        )
        return list(result.scalars())


async def dialogue_chunks(session_factory) -> list[KnowledgeChunk]:
    async with session_factory() as session:
        result = await session.execute(
            select(KnowledgeChunk)
            .where(KnowledgeChunk.content_type == "dialogue_qa")
            .order_by(KnowledgeChunk.id)
        )
        return list(result.scalars())


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["category", "questions", "answer"])
@pytest.mark.parametrize("existing_count", [0, 2])
async def test_merge_pii_is_discarded_before_authoritative_writes(
    session_factory, caplog, field, existing_count
):
    """A missing merge-output PII gate can insert, overwrite, or retire canonical rows."""
    async with session_factory.begin() as session:
        session.add_all([
            KnowledgeChunk(category="returns", questions="When?", answer="Seven days.",
                           content_type="dialogue_qa", vectorize_status="done",
                           vector_id=str(index + 1))
            for index in range(existing_count)
        ])
    await add_staging(session_factory, "pii", [("returns", "When?", "Seven days.")])
    values = {"conflict": False, "category": "returns", "questions": ["When?"], "answer": "Seven days."}
    values[field] = ["buyer@example.com"] if field == "questions" else "buyer@example.com"
    runtime = ShippingRuntime()
    with caplog.at_level(logging.INFO, logger="app.knowledge.deduplication"):
        stats = await DialogueDeduplicator(
            session_factory, runtime, FixedMerger(CanonicalQa(**values))
        ).run()
    assert stats.created == stats.updated == stats.kept == 0
    assert stats.discarded == 1
    assert await staging_statuses(session_factory) == ["discarded"]
    rows = await dialogue_chunks(session_factory)
    assert len(rows) == existing_count
    assert all(row.answer == "Seven days." and row.vectorize_status == "done" for row in rows)
    assert runtime.deleted == []
    assert any(getattr(record, "reason", None) == "discarded_pii" for record in caplog.records)
    assert "buyer@example.com" not in caplog.text


@pytest.mark.asyncio
async def test_real_merger_rejects_model_pii_before_supported_question_replacement(session_factory):
    """Replacing generated questions must not hide PII before the merge-output safety check."""
    await add_staging(session_factory, "unsafe-model", [("returns", "When?", "Seven days.")])
    merger = DialogueCanonicalMerger.__new__(DialogueCanonicalMerger)
    merger.chain = SimpleNamespace(ainvoke=AsyncMock(return_value=CanonicalQa(
        conflict=False, category="returns", questions=["buyer@example.com"], answer="Seven days."
    )))
    stats = await DialogueDeduplicator(session_factory, ShippingRuntime(), merger).run()
    assert stats.discarded == 1
    assert await staging_statuses(session_factory) == ["discarded"]
    assert await dialogue_chunks(session_factory) == []


def test_exact_hash_collapses_whitespace_and_question_order():
    """Whitespace or question ordering must not turn an exact duplicate into a new item."""
    left = NormalizedQa(
        "配送服务",
        ["邮费是多少？", "运费怎么收？"],
        "满 99 元包邮，否则 8 元。",
    )
    right = normalize_qa(
        SimpleNamespace(
            category=" 配送服务 ",
            questions="运费怎么收？\n邮费是多少？",
            answer="满   99 元包邮，否则 8 元。",
        )
    )

    assert content_fingerprint(left) == content_fingerprint(right)


def test_semantic_groups_normalize_vectors_and_use_transitive_union_find():
    """Raw magnitude and a non-transitive scan must not corrupt semantic components."""
    vectors = np.array(
        [
            [10.0, 0.0],
            [0.965926, 0.258819],
            [0.866025, 0.5],
            [0.0, 7.0],
        ]
    )

    assert semantic_groups(vectors, threshold=0.94) == [[0, 1, 2], [3]]


def test_semantic_groups_reject_zero_vectors():
    """A zero embedding must fail explicitly instead of producing invalid cosine decisions."""
    with pytest.raises(ValueError, match="zero-length"):
        semantic_groups(np.array([[0.0, 0.0], [1.0, 0.0]]), threshold=0.90)


@pytest.mark.asyncio
async def test_new_group_creates_one_pending_chunk_with_real_question_variants(
    session_factory,
):
    """Creating one chunk per staging row would defeat canonical deduplication."""
    await add_staging(
        session_factory,
        "batch-new",
        [
            ("配送服务", "邮费是多少？", "订单满99元包邮，否则运费8元。"),
            ("配送服务", "运费怎么收？", "订单满99元包邮，否则运费8元。"),
        ],
    )
    runtime = ShippingRuntime()
    merger = FixedMerger(
        CanonicalQa(
            conflict=False,
            category="配送服务",
            questions=["邮费是多少？", "运费怎么收？"],
            answer="订单满99元包邮，否则运费8元。",
        )
    )
    deduplicator = DialogueDeduplicator(
        session_factory, runtime, merger, threshold=0.90
    )

    stats = await deduplicator.run("batch-new")
    rows = await dialogue_chunks(session_factory)

    assert stats.created == 1
    assert len(rows) == 1
    assert rows[0].questions == "邮费是多少？\n运费怎么收？"
    assert rows[0].vector_id is None
    assert rows[0].vectorize_status == "pending"
    assert await staging_statuses(session_factory) == ["kept", "discarded"]
    assert len(runtime.calls) == 1


@pytest.mark.asyncio
async def test_merge_reuses_existing_id_and_requeues_changed_vector(
    session_factory,
):
    """A changed canonical row must retain its MySQL identity and invalidate its vector."""
    async with session_factory.begin() as session:
        existing = KnowledgeChunk(
            category="配送服务",
            questions="邮费是多少？",
            answer="订单满99元包邮，否则运费8元。",
            content_type="dialogue_qa",
            vector_id="vector-7",
            vectorize_status="done",
        )
        session.add(existing)
        await session.flush()
        old_id = existing.id
    await add_staging(
        session_factory,
        "batch-existing",
        [("配送服务", "运费怎么收？", "订单满99元包邮，否则运费8元。")],
    )
    merger = FixedMerger(
        CanonicalQa(
            conflict=False,
            category="配送服务",
            questions=["邮费是多少？", "运费怎么收？"],
            answer="订单满99元包邮，否则运费8元。",
        )
    )

    stats = await DialogueDeduplicator(
        session_factory, ShippingRuntime(), merger, threshold=0.90
    ).run("batch-existing")
    rows = await dialogue_chunks(session_factory)

    assert stats.updated == 1
    assert len(rows) == 1
    assert rows[0].id == old_id
    assert rows[0].vector_id is None
    assert rows[0].vectorize_status == "pending"


@pytest.mark.asyncio
async def test_merge_keeps_lowest_existing_id_and_retires_every_redundant_member(
    session_factory,
):
    """Updating only one member must not leave duplicate MySQL rows or vectors live."""
    async with session_factory.begin() as session:
        rows = [
            KnowledgeChunk(
                category="shipping",
                questions=question,
                answer="Shipping costs 8 yuan.",
                content_type="dialogue_qa",
                vector_id=str(index),
                vectorize_status="done",
            )
            for index, question in ((31, "What is shipping?"), (32, "Shipping fee?"))
        ]
        session.add_all(rows)
        await session.flush()
        existing_ids = [row.id for row in rows]
    await add_staging(
        session_factory,
        "batch-existing-duplicates",
        [("shipping", "How much is delivery?", "Shipping costs 8 yuan.")],
    )
    runtime = ShippingRuntime()
    merger = FixedMerger(
        CanonicalQa(
            conflict=False,
            category="shipping",
            questions=["What is shipping?", "Shipping fee?", "How much is delivery?"],
            answer="Shipping costs 8 yuan.",
        )
    )

    await DialogueDeduplicator(
        session_factory, runtime, merger, threshold=0.90
    ).run("batch-existing-duplicates")

    persisted = await dialogue_chunks(session_factory)
    assert [row.id for row in persisted] == [existing_ids[0]]
    assert persisted[0].questions == (
        "What is shipping?\nShipping fee?\nHow much is delivery?"
    )
    assert persisted[0].vector_id is None
    assert persisted[0].vectorize_status == "pending"
    assert runtime.deleted == [[existing_ids[1]]]


@pytest.mark.asyncio
async def test_runtime_delete_failure_prevents_any_mysql_decision(session_factory):
    """A runtime failure must happen before the authoritative SQL transaction."""
    async with session_factory.begin() as session:
        session.add_all(
            [
                KnowledgeChunk(
                    category="shipping",
                    questions=question,
                    answer="Shipping costs 8 yuan.",
                    content_type="dialogue_qa",
                    vector_id=str(index),
                    vectorize_status="done",
                )
                for index, question in ((41, "What is shipping?"), (42, "Shipping fee?"))
            ]
        )
    await add_staging(
        session_factory,
        "batch-delete-failure",
        [("shipping", "How much is delivery?", "Shipping costs 8 yuan.")],
    )

    class FailingDeleteRuntime(ShippingRuntime):
        async def delete(self, ids: list[int]) -> int:
            self.deleted.append(ids)
            raise RuntimeError("runtime delete failed")

    merger = FixedMerger(
        CanonicalQa(
            conflict=False,
            category="shipping",
            questions=["What is shipping?", "Shipping fee?", "How much is delivery?"],
            answer="Shipping costs 8 yuan.",
        )
    )

    with pytest.raises(RuntimeError, match="runtime delete failed"):
        await DialogueDeduplicator(
            session_factory, FailingDeleteRuntime(), merger, threshold=0.90
        ).run("batch-delete-failure")

    assert len(await dialogue_chunks(session_factory)) == 2
    assert await staging_statuses(session_factory) == ["extracted"]


@pytest.mark.asyncio
async def test_sql_failure_after_runtime_delete_is_idempotently_retryable(
    session_factory, monkeypatch
):
    """A rollback leaves staging retryable, and a missing vector may be deleted again."""
    async with session_factory.begin() as session:
        session.add_all(
            [
                KnowledgeChunk(
                    category="shipping",
                    questions=question,
                    answer="Shipping costs 8 yuan.",
                    content_type="dialogue_qa",
                    vector_id=str(index),
                    vectorize_status="done",
                )
                for index, question in ((51, "What is shipping?"), (52, "Shipping fee?"))
            ]
        )
    await add_staging(
        session_factory,
        "batch-sql-retry",
        [("shipping", "How much is delivery?", "Shipping costs 8 yuan.")],
    )
    runtime = ShippingRuntime()
    merger = FixedMerger(
        CanonicalQa(
            conflict=False,
            category="shipping",
            questions=["What is shipping?", "Shipping fee?", "How much is delivery?"],
            answer="Shipping costs 8 yuan.",
        )
    )
    original = KnowledgeRepository.set_staging_outcomes
    calls = 0

    async def fail_once(self, kept_id, discarded_ids):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("status write failed")
        await original(self, kept_id, discarded_ids)

    monkeypatch.setattr(KnowledgeRepository, "set_staging_outcomes", fail_once)
    deduplicator = DialogueDeduplicator(
        session_factory, runtime, merger, threshold=0.90
    )

    with pytest.raises(RuntimeError, match="status write failed"):
        await deduplicator.run("batch-sql-retry")
    assert len(await dialogue_chunks(session_factory)) == 2
    assert await staging_statuses(session_factory) == ["extracted"]

    await deduplicator.run("batch-sql-retry")
    assert len(await dialogue_chunks(session_factory)) == 1
    assert len(runtime.deleted) == 2
    assert runtime.deleted[0] == runtime.deleted[1]
    assert await staging_statuses(session_factory) == ["kept"]


@pytest.mark.asyncio
async def test_exact_existing_merge_preserves_current_vector(session_factory):
    """An unchanged canonical text must not cause needless vector reprocessing."""
    async with session_factory.begin() as session:
        session.add(
            KnowledgeChunk(
                category="配送服务",
                questions="邮费是多少？",
                answer="订单满99元包邮，否则运费8元。",
                content_type="dialogue_qa",
                vector_id="vector-1",
                vectorize_status="done",
            )
        )
    await add_staging(
        session_factory,
        "batch-exact",
        [("配送服务", "邮费是多少？", "订单满99元包邮，否则运费8元。")],
    )
    merger = FixedMerger(
        CanonicalQa(
            conflict=False,
            category="配送服务",
            questions=["邮费是多少？"],
            answer="订单满99元包邮，否则运费8元。",
        )
    )

    stats = await DialogueDeduplicator(
        session_factory, ShippingRuntime(), merger, threshold=0.90
    ).run("batch-exact")
    row = (await dialogue_chunks(session_factory))[0]

    assert stats.updated == 0
    assert row.vector_id == "vector-1"
    assert row.vectorize_status == "done"
    assert await staging_statuses(session_factory) == ["kept"]


@pytest.mark.asyncio
async def test_conflict_discards_all_new_staging_and_writes_no_chunk(session_factory):
    """Contradictory new facts must not create an arbitrary authoritative answer."""
    await add_staging(
        session_factory,
        "batch-conflict",
        [
            ("配送服务", "邮费是多少？", "运费8元。"),
            ("配送服务", "运费怎么收？", "运费10元。"),
        ],
    )
    merger = FixedMerger(
        CanonicalQa(
            conflict=True,
            category="配送服务",
            questions=["邮费是多少？", "运费怎么收？"],
            answer="答案冲突。",
        )
    )

    stats = await DialogueDeduplicator(
        session_factory, ShippingRuntime(), merger, threshold=0.90
    ).run("batch-conflict")

    assert stats.conflicts == 1
    assert await staging_statuses(session_factory) == ["discarded", "discarded"]
    assert await dialogue_chunks(session_factory) == []


@pytest.mark.asyncio
async def test_conflict_with_existing_keeps_authoritative_row(session_factory):
    """A conflicting staging answer must never overwrite the authoritative chunk."""
    async with session_factory.begin() as session:
        existing = KnowledgeChunk(
            category="配送服务",
            questions="邮费是多少？",
            answer="运费8元。",
            content_type="dialogue_qa",
            vector_id="vector-authoritative",
            vectorize_status="done",
        )
        session.add(existing)
        await session.flush()
        old_id = existing.id
    await add_staging(
        session_factory,
        "batch-existing-conflict",
        [("配送服务", "运费怎么收？", "运费10元。")],
    )
    merger = FixedMerger(
        CanonicalQa(
            conflict=True,
            category="配送服务",
            questions=["邮费是多少？", "运费怎么收？"],
            answer="答案冲突。",
        )
    )

    await DialogueDeduplicator(
        session_factory, ShippingRuntime(), merger, threshold=0.90
    ).run("batch-existing-conflict")
    row = (await dialogue_chunks(session_factory))[0]

    assert row.id == old_id
    assert (row.questions, row.answer, row.vector_id, row.vectorize_status) == (
        "邮费是多少？",
        "运费8元。",
        "vector-authoritative",
        "done",
    )
    assert await staging_statuses(session_factory) == ["discarded"]


@pytest.mark.asyncio
async def test_canonical_merger_sends_only_evidence_fields_to_chain():
    """Database IDs or source metadata must not leak into the merge prompt."""
    merger = DialogueCanonicalMerger.__new__(DialogueCanonicalMerger)
    merger.chain = SimpleNamespace(
        ainvoke=AsyncMock(
            return_value=CanonicalQa(
                conflict=False,
                category="配送服务",
                questions=["邮费是多少？"],
                answer="运费8元。",
            )
        )
    )

    result = await merger.merge(
        [NormalizedQa("配送服务", ["邮费是多少？"], "运费8元。")]
    )

    payload = json.loads(merger.chain.ainvoke.await_args.args[0]["candidates_json"])
    assert payload == [
        {"category": "配送服务", "questions": ["邮费是多少？"], "answer": "运费8元。"}
    ]
    assert result.conflict is False


@pytest.mark.asyncio
async def test_empty_batch_does_not_call_external_services(session_factory):
    """A no-op run must not spend embedding or LLM requests."""
    runtime = ShippingRuntime()
    merger = FixedMerger(
        CanonicalQa(
            conflict=False,
            category="配送服务",
            questions=["邮费是多少？"],
            answer="运费8元。",
        )
    )

    stats = await DialogueDeduplicator(
        session_factory, runtime, merger, threshold=0.90
    ).run("missing")

    assert stats.staging == 0
    assert runtime.calls == []
    assert merger.calls == []
    async with session_factory() as session:
        assert await session.scalar(select(func.count(KnowledgeChunk.id))) == 0


@pytest.mark.asyncio
async def test_write_failure_rolls_back_chunk_and_all_staging_outcomes(
    session_factory, monkeypatch
):
    """Committing a chunk before staging outcomes would make retries non-atomic."""
    await add_staging(
        session_factory,
        "batch-rollback",
        [("配送服务", "邮费是多少？", "运费8元。")],
    )
    merger = FixedMerger(
        CanonicalQa(
            conflict=False,
            category="配送服务",
            questions=["邮费是多少？"],
            answer="运费8元。",
        )
    )

    async def fail_outcomes(*args, **kwargs):
        raise RuntimeError("status write failed")

    monkeypatch.setattr(
        KnowledgeRepository, "set_staging_outcomes", fail_outcomes
    )

    with pytest.raises(RuntimeError, match="status write failed"):
        await DialogueDeduplicator(
            session_factory, ShippingRuntime(), merger, threshold=0.90
        ).run("batch-rollback")

    assert await dialogue_chunks(session_factory) == []
    assert await staging_statuses(session_factory) == ["extracted"]


def test_merger_refuses_any_model_other_than_fixed_deepseek(monkeypatch):
    """Merge injection must not bypass the fixed model and endpoint contract."""
    from app.knowledge import deduplication

    monkeypatch.setattr(deduplication.settings, "extraction_model", "other-model")

    with pytest.raises(MergeConfigurationError, match="deepseek-flash"):
        DialogueCanonicalMerger()


def test_dedupe_evaluation_scores_pairs_and_conflicts_independently():
    """Case-level matching alone must not hide false duplicate pairs or conflict misses."""
    score = score_dedupe_groups(
        actual_groups=[[0, 1, 2], [3]],
        expected_groups=[[0, 1], [2, 3]],
        actual_conflict=False,
        expected_conflict=True,
    )

    assert score == {
        "true_positive": 1,
        "false_positive": 2,
        "false_negative": 1,
        "conflict_correct": False,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "actual_category,actual_answer",
    [
        ("invented category", "Shipping costs 8 yuan."),
        ("shipping", "Shipping is free."),
    ],
)
async def test_dedupe_evaluation_fails_altered_canonical_fields(
    tmp_path, monkeypatch, actual_category, actual_answer
):
    """Correct grouping and questions cannot hide a changed canonical fact."""
    dataset = tmp_path / "dedupe.jsonl"
    dataset.write_text(
        json.dumps(
            {
                "id": "literal-canonical",
                "items": [
                    {
                        "category": "shipping",
                        "question": "What is shipping?",
                        "answer": "Shipping costs 8 yuan.",
                    },
                    {
                        "category": "shipping",
                        "question": "Shipping fee?",
                        "answer": "Shipping costs 8 yuan.",
                    },
                ],
                "expected": {
                    "groups": [[0, 1]],
                    "questions": ["What is shipping?", "Shipping fee?"],
                    "canonical": [
                        {
                            "category": "shipping",
                            "answer": "Shipping costs 8 yuan.",
                        }
                    ],
                    "conflict": False,
                },
            }
        ),
        encoding="utf-8",
    )

    class FakeRuntime:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

    class FakeMerger:
        async def merge(self, items):
            return CanonicalQa(
                conflict=False,
                category=actual_category,
                questions=["What is shipping?", "Shipping fee?"],
                answer=actual_answer,
            )

    async def fixed_groups(*args, **kwargs):
        return [[0, 1]]

    monkeypatch.setattr(evaluate_knowledge, "KnowledgeRuntimeClient", FakeRuntime)
    monkeypatch.setattr(evaluate_knowledge, "DialogueCanonicalMerger", FakeMerger)
    monkeypatch.setattr(evaluate_knowledge, "dedupe_groups", fixed_groups)

    assert await evaluate_knowledge.evaluate_dedupe(dataset) == 1


@pytest.mark.asyncio
async def test_decision_audit_log_contains_ids_and_reason_but_no_qa_text(
    session_factory, caplog
):
    """Production decision audit records must never disclose raw knowledge text."""
    await add_staging(
        session_factory,
        "batch-audit",
        [("secret-category", "customer@example.com", "credential=do-not-log")],
    )
    merger = FixedMerger(
        CanonicalQa(
            conflict=False,
            category="secret-category",
            questions=["customer@example.com"],
            answer="credential=do-not-log",
        )
    )

    with caplog.at_level(logging.INFO, logger="app.knowledge.deduplication"):
        await DialogueDeduplicator(
            session_factory, ShippingRuntime(), merger, threshold=0.90
        ).run("batch-audit")

    records = [
        record
        for record in caplog.records
        if record.getMessage() == "knowledge_dedupe_decision"
    ]
    assert len(records) == 1
    assert records[0].staging_ids == [1]
    assert records[0].existing_chunk_ids == []
    assert records[0].reason == "discarded_pii"
    assert await staging_statuses(session_factory) == ["discarded"]
    assert await dialogue_chunks(session_factory) == []
    serialized = " ".join(str(value) for value in records[0].__dict__.values())
    assert "customer@example.com" not in serialized
    assert "credential=do-not-log" not in serialized


def test_evaluation_cli_accepts_versioned_dedupe_dataset():
    """Without the dedupe subcommand the labeled validation cannot be reproduced."""
    args = parse_args(["dedupe", "--dataset", "evals/ch03/dedupe-v1.jsonl"])

    assert args.command == "dedupe"
    assert args.dataset.as_posix() == "evals/ch03/dedupe-v1.jsonl"
