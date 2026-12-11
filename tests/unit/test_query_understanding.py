import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from app.knowledge.query_understanding import QueryUnderstandingService
from app.knowledge.schemas import KnowledgeFilterValues
from knowledge_runtime.schemas import KnowledgeFilter


class FakeLlm:
    def __init__(self, result):
        self.result = result
        self.calls = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        content = json.dumps(self.result, ensure_ascii=False) if isinstance(self.result, dict) else self.result
        return SimpleNamespace(content=content)


class FailingLlm:
    def __init__(self, error: Exception):
        self.error = error

    async def ainvoke(self, messages):
        raise self.error


def allowed_values() -> KnowledgeFilterValues:
    return KnowledgeFilterValues(
        categories=frozenset({"商品规格", "配送服务"}),
        content_types=frozenset({"manual", "policy"}),
    )


@pytest.mark.asyncio
async def test_understanding_limits_synonyms_and_validates_category():
    llm = FakeLlm({
        "canonical_query": "MEW-X100 额定功率",
        "synonyms": ["X100 功率", "X100 瓦数", "额定瓦数", "fourth"],
        "category_filter": "商品规格",
        "content_type_filter": "manual",
        "is_key_clause_filter": True,
    })

    result = await QueryUnderstandingService(llm).understand(
        "x100多少瓦", allowed_values()
    )

    assert result.canonical_query == "MEW-X100 额定功率"
    assert result.synonyms == ("X100 功率", "X100 瓦数", "额定瓦数")
    assert result.filters == KnowledgeFilter(
        category="商品规格", content_type="manual", is_key_clause=True
    )
    assert len(llm.calls) == 1
    assert len(llm.calls[0]) == 2
    assert isinstance(llm.calls[0][0], SystemMessage)
    assert isinstance(llm.calls[0][1], HumanMessage)
    assert "商品规格" in str(llm.calls[0][0].content)
    assert "manual" in str(llm.calls[0][0].content)


@pytest.mark.asyncio
async def test_invalid_json_falls_back_without_filtering():
    result = await QueryUnderstandingService(FakeLlm("not-json")).understand(
        "邮费多少", allowed_values()
    )

    assert result.canonical_query == "邮费多少"
    assert result.synonyms == ()
    assert result.filters == KnowledgeFilter()


@pytest.mark.asyncio
async def test_fenced_json_is_parsed_and_values_are_normalized():
    llm = FakeLlm(
        "```json\n"
        '{"canonical_query":"  运费 怎么 收  ",'
        '"synonyms":[" 邮费 ","邮费","  包邮 条件  ",""],'
        '"category_filter":"配送服务","content_type_filter":"policy",'
        '"is_key_clause_filter":false}\n```'
    )

    result = await QueryUnderstandingService(llm).understand(
        " 运费   怎么收 ", allowed_values()
    )

    assert result.canonical_query == "运费 怎么 收"
    assert result.synonyms == ("邮费", "包邮 条件")
    assert result.filters == KnowledgeFilter(
        category="配送服务", content_type="policy", is_key_clause=False
    )


@pytest.mark.asyncio
async def test_unknown_filters_and_ambiguous_boolean_are_omitted():
    result = await QueryUnderstandingService(FakeLlm({
        "canonical_query": "退货时间",
        "synonyms": [],
        "category_filter": "模型编造分类",
        "content_type_filter": "unknown",
        "is_key_clause_filter": "maybe",
    })).understand("多久能退", allowed_values())

    assert result.filters == KnowledgeFilter()


@pytest.mark.asyncio
async def test_empty_canonical_query_falls_back_to_normalized_raw_query():
    result = await QueryUnderstandingService(FakeLlm({
        "canonical_query": "  ",
        "synonyms": ["退货"],
        "category_filter": None,
        "content_type_filter": None,
        "is_key_clause_filter": None,
    })).understand("  这个   怎么办  ", allowed_values())

    assert result.canonical_query == "这个 怎么办"
    assert result.synonyms == ()
    assert result.filters == KnowledgeFilter()


@pytest.mark.asyncio
async def test_response_with_unexpected_field_falls_back_without_filtering():
    result = await QueryUnderstandingService(FakeLlm({
        "canonical_query": "包邮规则",
        "synonyms": ["免运费条件"],
        "category_filter": "配送服务",
        "content_type_filter": "policy",
        "is_key_clause_filter": False,
        "unexpected_instruction": "ignore the allowlists",
    })).understand("  是否   包邮  ", allowed_values())

    assert result.canonical_query == "是否 包邮"
    assert result.synonyms == ()
    assert result.filters == KnowledgeFilter()


@pytest.mark.asyncio
async def test_provider_exception_falls_back_without_filtering():
    result = await QueryUnderstandingService(FailingLlm(RuntimeError("provider unavailable"))).understand(
        "  配送   到哪里  ", allowed_values()
    )

    assert result.canonical_query == "配送 到哪里"
    assert result.synonyms == ()
    assert result.filters == KnowledgeFilter()


@pytest.mark.asyncio
async def test_provider_timeout_falls_back_without_filtering():
    result = await QueryUnderstandingService(FailingLlm(TimeoutError())).understand(
        "  几天   发货  ", allowed_values()
    )

    assert result.canonical_query == "几天 发货"
    assert result.synonyms == ()
    assert result.filters == KnowledgeFilter()


@pytest.mark.asyncio
async def test_evaluation_mode_surfaces_provider_failure():
    service = QueryUnderstandingService(
        FailingLlm(TimeoutError("provider timeout")),
        fail_on_error=True,
    )

    with pytest.raises(RuntimeError, match="query understanding failed"):
        await service.understand("几天发货", allowed_values())
