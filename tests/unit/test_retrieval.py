"""Behavior tests for structured authoritative knowledge retrieval."""

import json

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.config import Settings
from app.database import Base
from app.knowledge.query_understanding import QueryUnderstandingService
from app.knowledge.runtime_client import KnowledgeRuntimeUnavailable
from app.knowledge.schemas import QueryUnderstanding
from app.models.db_models import KnowledgeChunk
from app.tools.implementations.query_faq import query_faq
from knowledge_runtime.schemas import KnowledgeFilter, SearchHit


class FakeRuntime:
    def __init__(self, hits: list[SearchHit] | None = None, error: Exception | None = None):
        self.hits = hits or []
        self.error = error
        self.requests = []

    async def search(self, request):
        self.requests.append(request)
        if self.error is not None:
            raise self.error
        return self.hits


class SequenceRuntime:
    def __init__(self, responses: list[list[SearchHit]]):
        self.responses = list(responses)
        self.requests = []

    async def search(self, request):
        self.requests.append(request)
        return self.responses.pop(0)


class FakeUnderstanding:
    def __init__(self, result: QueryUnderstanding):
        self.result = result

    async def understand(self, raw_query, allowed):
        return self.result


@pytest_asyncio.fixture
async def session():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        yield session
    await engine.dispose()


def service(session, runtime, understanding, min_score=0.5):
    from app.knowledge.retrieval import RetrievalService

    return RetrievalService(
        session=session,
        runtime=runtime,
        understanding=FakeUnderstanding(understanding),
        dense_top_k=50,
        bm25_top_k=50,
        top_k=10,
        min_score=min_score,
    )


@pytest.mark.asyncio
async def test_retrieval_builds_queries_and_authoritative_citations(session):
    done = KnowledgeChunk(
        id=10,
        category="配送服务",
        questions="邮费怎么收",
        answer="普通订单运费为 8 元。",
        section_path="配送服务 > 运费说明",
        content_type="manual",
        vectorize_status="done",
    )
    pending = KnowledgeChunk(
        id=20,
        category="配送服务",
        questions="pending question",
        answer="must not leak",
        vectorize_status="pending",
    )
    session.add_all([done, pending])
    await session.commit()
    runtime = FakeRuntime([
        SearchHit(id=999, score=0.99),
        SearchHit(id=20, score=0.95),
        SearchHit(id=10, score=0.91),
    ])
    understood = QueryUnderstanding(
        canonical_query="运费怎么收",
        synonyms=("邮资", "运费怎么收", "邮资"),
        filters=KnowledgeFilter(category="配送服务"),
    )

    result = await service(session, runtime, understood).query("邮费是多少")

    request = runtime.requests[0]
    assert request.dense_query == "运费怎么收"
    assert request.bm25_query == "邮费是多少 运费怎么收 邮资"
    assert request.strategy == "hybrid_rerank"
    assert request.filters.category == "配送服务"
    assert (request.dense_limit, request.bm25_limit, request.limit) == (50, 50, 10)
    assert result.status == "ok"
    assert result.canonical_query == "运费怎么收"
    assert [item.citation for item in result.evidence] == [1]
    assert result.evidence[0].chunk_id == 10
    assert result.evidence[0].score == 0.91
    assert result.evidence[0].section_path == "配送服务 > 运费说明"
    assert result.evidence[0].answer == "普通订单运费为 8 元。"


@pytest.mark.asyncio
async def test_filtered_empty_result_retries_once_without_filters(session):
    row = KnowledgeChunk(
        id=1,
        category="配送服务",
        questions="满 99 元是否包邮",
        answer="单笔订单实付满 99 元免运费。",
        section_path="配送服务 > 运费说明",
        content_type="manual",
        vectorize_status="done",
    )
    session.add(row)
    await session.commit()
    runtime = SequenceRuntime([
        [],
        [SearchHit(id=1, score=0.91)],
    ])
    understood = QueryUnderstanding(
        canonical_query="满 99 元是否包邮",
        filters=KnowledgeFilter(category="配送服务", content_type="policy"),
    )

    result = await service(session, runtime, understood).query(
        "买够九十九块是不是就不用出邮费了？"
    )

    assert result.status == "ok"
    assert [item.chunk_id for item in result.evidence] == [1]
    assert len(runtime.requests) == 2
    assert runtime.requests[0].filters.model_dump() == {
        "category": "配送服务",
        "content_type": "policy",
        "is_key_clause": None,
    }
    retry = runtime.requests[1]
    assert retry.filters == KnowledgeFilter()
    assert retry.dense_query == runtime.requests[0].dense_query
    assert retry.bm25_query == runtime.requests[0].bm25_query
    assert retry.strategy == runtime.requests[0].strategy
    assert (retry.dense_limit, retry.bm25_limit, retry.limit) == (50, 50, 10)


@pytest.mark.asyncio
async def test_unfiltered_empty_result_does_not_retry(session):
    runtime = SequenceRuntime([[]])
    understood = QueryUnderstanding(canonical_query="知识库里不存在的问题")

    result = await service(session, runtime, understood).query(
        "知识库里不存在的问题"
    )

    assert result.status == "low_confidence"
    assert result.reason == "no_candidates"
    assert len(runtime.requests) == 1


@pytest.mark.asyncio
async def test_nonempty_but_irrelevant_inferred_filter_retries_global_search(session):
    session.add_all([
        KnowledgeChunk(id=8, category='退换货与订单政策', questions='商品有质保吗？',
                       answer='电子产品提供1年保修。', vectorize_status='done'),
        KnowledgeChunk(id=14, category='商品规格', questions='X100 Pro规格',
                       answer='功率100W。', vectorize_status='done'),
    ])
    await session.commit()
    runtime = SequenceRuntime([[SearchHit(id=14, score=0.00005)],
                               [SearchHit(id=8, score=0.91), SearchHit(id=14, score=0.00005)]])
    understood = QueryUnderstanding(canonical_query='电子产品保修期是多久',
                                    filters=KnowledgeFilter(category='商品规格'))
    result = await service(session, runtime, understood).query('电子产品保修期是多久')
    assert result.status == 'ok'
    assert result.evidence[0].chunk_id == 8
    assert len(runtime.requests) == 2
    assert runtime.requests[1].filters == KnowledgeFilter()


@pytest.mark.asyncio
async def test_explicit_category_constraint_is_not_silently_broadened(session):
    session.add(KnowledgeChunk(id=14, category='商品规格', questions='X100 Pro规格',
                              answer='功率100W。', vectorize_status='done'))
    await session.commit()
    runtime = SequenceRuntime([[SearchHit(id=14, score=0.00005)]])
    understood = QueryUnderstanding(canonical_query='仅在商品规格分类查防水认证',
                                    filters=KnowledgeFilter(category='商品规格'))
    result = await service(session, runtime, understood).query('仅在商品规格分类查防水认证')
    assert result.status == 'low_confidence'
    assert len(runtime.requests) == 1


@pytest.mark.asyncio
async def test_hybrid_rerank_low_score_returns_machine_readable_gate(session):
    session.add(KnowledgeChunk(
        id=1,
        category="test",
        questions="unknown",
        answer="unknown answer",
        vectorize_status="done",
    ))
    await session.commit()
    runtime = FakeRuntime([SearchHit(id=1, score=0.2)])
    understood = QueryUnderstanding(canonical_query="未知问题")

    result = await service(session, runtime, understood, min_score=0.5).query("未知问题")

    assert result.status == "low_confidence"
    assert result.reason == "rerank_score_below_threshold"
    assert result.evidence[0].chunk_id == 1
    assert result.evidence[0].answer == "unknown answer"
    assert result.evidence[0].score == 0.2


@pytest.mark.asyncio
async def test_missing_high_score_cannot_bypass_authoritative_score_gate(session):
    session.add(KnowledgeChunk(
        id=2,
        category="test",
        questions="authoritative",
        answer="answer",
        vectorize_status="done",
    ))
    await session.commit()
    runtime = FakeRuntime([
        SearchHit(id=999, score=0.99),
        SearchHit(id=2, score=0.2),
    ])
    understood = QueryUnderstanding(canonical_query="question")

    result = await service(session, runtime, understood, min_score=0.5).query("question")

    assert result.status == "low_confidence"
    assert result.reason == "rerank_score_below_threshold"
    assert [item.chunk_id for item in result.evidence] == [2]


@pytest.mark.asyncio
async def test_dense_strategy_does_not_apply_rerank_threshold(session):
    row = KnowledgeChunk(
        id=1,
        category="test",
        questions="question",
        answer="answer",
        vectorize_status="done",
    )
    session.add(row)
    await session.commit()
    runtime = FakeRuntime([SearchHit(id=1, score=0.2)])
    understood = QueryUnderstanding(canonical_query="question")

    result = await service(session, runtime, understood, min_score=0.5).query(
        "question", strategy="dense"
    )

    assert result.status == "ok"


@pytest.mark.asyncio
async def test_runtime_failure_is_unavailable_not_low_confidence(session):
    runtime = FakeRuntime(error=KnowledgeRuntimeUnavailable("runtime unavailable"))
    understood = QueryUnderstanding(canonical_query="邮费")

    result = await service(session, runtime, understood).query("邮费")

    assert result.model_dump() == {
        "status": "unavailable",
        "canonical_query": "邮费",
        "reason": "knowledge_runtime_unavailable",
        "evidence": [],
    }


@pytest.mark.asyncio
async def test_query_faq_keeps_visible_contract_and_returns_json(session, monkeypatch):
    row = KnowledgeChunk(
        category="配送服务",
        questions="邮费怎么收",
        answer="普通订单运费为 8 元。",
        section_path="配送服务 > 运费说明",
        content_type="manual",
        vectorize_status="done",
    )
    session.add(row)
    await session.commit()

    async def understand(_self, raw_query, allowed):
        return QueryUnderstanding(canonical_query=raw_query)

    async def search(_self, request):
        return [SearchHit(id=row.id, score=0.9)]

    monkeypatch.setattr(QueryUnderstandingService, "understand", understand)
    from app.knowledge.runtime_client import KnowledgeRuntimeClient
    monkeypatch.setattr(KnowledgeRuntimeClient, "search", search)

    payload = await query_faq.ainvoke({"keywords": "邮费多少", "db": session})
    result = json.loads(payload)
    schema = query_faq.tool_call_schema.model_json_schema()

    assert list(schema["properties"]) == ["keywords"]
    assert schema["required"] == ["keywords"]
    assert result["status"] == "ok"
    assert result["evidence"][0]["citation"] == 1
    assert result["evidence"][0]["section_path"].endswith("运费说明")


def test_default_rerank_threshold_matches_live_calibration(monkeypatch):
    monkeypatch.delenv("KNOWLEDGE_RERANK_MIN_SCORE", raising=False)
    config = Settings(
        openai_api_base="https://example.invalid/v1",
        openai_api_key="test-key",
        model_name="test-model",
        database_url="sqlite+aiosqlite:///:memory:",
        _env_file=None,
    )
    assert config.knowledge_rerank_min_score == 0.04430599988743972
