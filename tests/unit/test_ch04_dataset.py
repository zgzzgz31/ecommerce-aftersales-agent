"""Structural and authoritative-ingestion validation for the ch04 eval set."""

from collections import Counter
import json
from pathlib import Path

import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.knowledge.document_ingestion import DocumentIngestor
from app.models.db_models import KnowledgeChunk


PROJECT_ROOT = Path(__file__).parents[2]
DATASET = PROJECT_ROOT / "evals" / "ch04" / "retrieval-v1.jsonl"
SOURCE_ROOT = PROJECT_ROOT / "knowledge-sources"
BUCKETS = ("A_policy", "B_model", "C_colloquial", "D_unknown", "E_multi")
DIFFICULTIES = ("easy", "medium", "hard")
BUCKET_BY_PREFIX = {
    "A": "A_policy",
    "B": "B_model",
    "C": "C_colloquial",
    "D": "D_unknown",
    "E": "E_multi",
}
FIELDS = {
    "id",
    "bucket",
    "difficulty",
    "query",
    "ground_truth",
    "answerable",
    "expected_facts",
}


def load_cases(path: Path = DATASET) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def test_dataset_has_balanced_unique_cases():
    cases = load_cases()

    assert len(cases) == 50
    assert {case["id"] for case in cases} == {
        f"{prefix}{number:02d}" for prefix in "ABCDE" for number in range(1, 11)
    }
    assert Counter(case["bucket"] for case in cases) == {
        bucket: 10 for bucket in BUCKETS
    }
    assert all(set(case) == FIELDS for case in cases)
    assert all(case["difficulty"] in DIFFICULTIES for case in cases)
    assert all(isinstance(case["query"], str) and case["query"] for case in cases)
    assert all(isinstance(case["answerable"], bool) for case in cases)
    assert all(case["bucket"] == BUCKET_BY_PREFIX[case["id"][0]] for case in cases)
    assert all(case["answerable"] == (case["id"][0] != "D") for case in cases)
    for bucket in BUCKETS:
        difficulties = Counter(
            case["difficulty"] for case in cases if case["bucket"] == bucket
        )
        assert all(difficulties[difficulty] >= 2 for difficulty in DIFFICULTIES)

    answerable = [case for case in cases if case["answerable"]]
    unknown = [case for case in cases if not case["answerable"]]
    assert all(case["ground_truth"] and case["expected_facts"] for case in answerable)
    assert all(not case["ground_truth"] and not case["expected_facts"] for case in unknown)
    for case in answerable:
        assert len(case["ground_truth"]) == len(case["expected_facts"])
        assert all(
            isinstance(fact, str) and fact.strip()
            for fact in case["expected_facts"]
        )
        for selector, expected_fact in zip(
            case["ground_truth"], case["expected_facts"], strict=True
        ):
            assert set(selector) == {"section_path_suffix", "answer_contains"}
            assert all(isinstance(value, str) and value for value in selector.values())
            assert _without_space(selector["answer_contains"]) in _without_space(
                expected_fact
            )


def _without_space(value: str) -> str:
    return "".join(value.split())


@pytest_asyncio.fixture
async def session_factory():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    await engine.dispose()


@pytest.mark.asyncio
async def test_answerable_selectors_resolve_from_authoritative_ingested_chunks(
    session_factory,
):
    ingestor = DocumentIngestor(session_factory, SOURCE_ROOT, 800, 120, 1600)
    for source in sorted(SOURCE_ROOT.rglob("*.md")):
        if source.name.lower() != "readme.md":
            await ingestor.ingest_file(source)

    async with session_factory() as session:
        chunks = list((await session.scalars(select(KnowledgeChunk))).all())

    for case in (case for case in load_cases() if case["answerable"]):
        for selector in case["ground_truth"]:
            matches = [
                chunk
                for chunk in chunks
                if (
                (chunk.section_path or "").endswith(selector["section_path_suffix"])
                and selector["answer_contains"] in chunk.answer
                )
            ]
            assert len(matches) == 1, (
                f"{case['id']} resolved {selector} to {len(matches)} chunks"
            )
