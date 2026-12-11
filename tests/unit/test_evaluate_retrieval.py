"""Retrieval acceptance must fail on rejected critical positives or accepted negatives."""

import json
from types import SimpleNamespace

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base
from app.models.db_models import KnowledgeChunk
from scripts import evaluate_knowledge as evaluation


@pytest_asyncio.fixture
async def session_factory(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    monkeypatch.setattr(evaluation, "AsyncSessionLocal", factory)
    async with factory.begin() as session:
        session.add(KnowledgeChunk(id=1, category="returns", questions="When?", answer="Seven days.",
                    section_path="policy > deadline", vectorize_status="done", vector_id="1"))
    yield factory
    await engine.dispose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("positive_score", "negative_score", "expected_code"),
    [(0.8, 0.2, 0), (0.4, 0.2, 1), (0.8, 0.5, 1)],
)
async def test_retrieval_gate_uses_tested_threshold(
    session_factory, monkeypatch, tmp_path, capsys, positive_score, negative_score, expected_code
):
    """Unconditional zero or ungated Top-5 recall falsely passes acceptance at the current threshold."""
    records = [
        {"query": "positive", "expected_section": "deadline", "relevant": True, "critical": True},
        {"query": "negative", "expected_section": None, "relevant": False, "critical": False},
    ]
    dataset = tmp_path / "retrieval.jsonl"
    dataset.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")

    class Client:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *args): pass
        async def post(self, path, json):
            query = json["dense_query"]
            assert json == {
                "dense_query": query,
                "bm25_query": query,
                "strategy": "dense",
                "filters": {
                    "category": None,
                    "content_type": None,
                    "is_key_clause": None,
                },
                "dense_limit": 50,
                "bm25_limit": 50,
                "limit": 5,
            }
            score = positive_score if query == "positive" else negative_score
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"hits": [{"id": 1, "score": score}]})

    monkeypatch.setattr(evaluation.httpx, "AsyncClient", Client)
    monkeypatch.setattr(evaluation.settings, "knowledge_retrieval_min_score", 0.5)
    code = await evaluation.evaluate_retrieval(dataset)
    summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    assert code == expected_code
    assert summary["passed"] is (expected_code == 0)
    assert summary["current_min_score"] == 0.5
