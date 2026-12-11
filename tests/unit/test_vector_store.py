from __future__ import annotations

import pytest
from pymilvus import FunctionType, MilvusException, RRFRanker

from knowledge_runtime.schemas import KnowledgeFilter, KnowledgeSearchRequest, KnowledgeUpsertItem
from knowledge_runtime.vector_store import MilvusKnowledgeStore, build_filter


class FakeSchema:
    def __init__(self) -> None:
        self.fields: dict[str, dict[str, object]] = {}
        self.functions = []

    def add_field(self, name, data_type, **kwargs) -> None:
        self.fields[name] = {"data_type": data_type, **kwargs}

    def add_function(self, function) -> None:
        # The fake exposes the constructor argument under the contract name used below.
        function.function_type = function.type
        self.functions.append(function)


class FakeIndexes:
    def __init__(self) -> None:
        self.indexes: list[dict[str, object]] = []

    def add_index(self, field_name: str, **kwargs) -> None:
        self.indexes.append({"field_name": field_name, **kwargs})


class FakeMilvusClient:
    def __init__(self, collection_exists: bool = False, row_count: int = 2) -> None:
        self.collection_exists = collection_exists
        self.schema: FakeSchema | None = None
        self.indexes: FakeIndexes | None = None
        self.last_upsert = None
        self.last_search = None
        self.last_hybrid_requests = None
        self.last_ranker = None
        self.last_hybrid_limit = None
        self.search_rows = [[{"id": 7, "text": "MEW-X100", "distance": 0.95}]]
        self.hybrid_rows = [[{"id": 8, "text": "MEW-X100", "distance": 0.8}]]
        self.drop_count = 0
        self.create_count = 0
        self.row_count = row_count

    def has_collection(self, _collection: str) -> bool:
        return self.collection_exists

    def create_schema(self, **_kwargs) -> FakeSchema:
        self.schema = FakeSchema()
        return self.schema

    def prepare_index_params(self) -> FakeIndexes:
        self.indexes = FakeIndexes()
        return self.indexes

    def create_collection(self, _collection: str, schema, index_params) -> None:
        assert schema is self.schema
        assert index_params is self.indexes
        self.collection_exists = True
        self.create_count += 1

    def drop_collection(self, _collection: str) -> None:
        self.collection_exists = False
        self.drop_count += 1

    def load_collection(self, _collection: str) -> None:
        pass

    def upsert(self, _collection: str, data: list[dict[str, object]]) -> dict[str, object]:
        self.last_upsert = data
        return {"ids": [row["id"] for row in data], "upsert_count": len(data)}

    def search(self, *args, **kwargs):
        self.last_search = (args, kwargs)
        return self.search_rows

    def hybrid_search(self, _collection, requests, ranker, limit, output_fields):
        if self.row_count == 0:
            raise MilvusException(message="service internal error: unsupported ID type")
        self.last_hybrid_requests = requests
        self.last_ranker = ranker
        self.last_hybrid_limit = limit
        self.last_hybrid_output_fields = output_fields
        return self.hybrid_rows

    def delete(self, _collection: str, ids: list[int]) -> dict[str, int]:
        return {"delete_count": len(ids)}

    def get_collection_stats(self, _collection: str) -> dict[str, str]:
        return {"row_count": str(self.row_count)}

    def close(self) -> None:
        pass


@pytest.fixture
def fake_client() -> FakeMilvusClient:
    return FakeMilvusClient()


@pytest.fixture
def store(fake_client: FakeMilvusClient) -> MilvusKnowledgeStore:
    return MilvusKnowledgeStore("http://milvus:19530", "knowledge", 1024, client=fake_client)


def request(strategy: str, filters: KnowledgeFilter | None = None) -> KnowledgeSearchRequest:
    return KnowledgeSearchRequest(
        dense_query="MEW-X100 功率",
        bm25_query="MEW-X100 功率 参数",
        strategy=strategy,
        filters=filters or KnowledgeFilter(),
    )


def test_collection_schema_has_native_chinese_bm25(fake_client):
    MilvusKnowledgeStore("http://milvus:19530", "knowledge", 1024, client=fake_client)

    assert fake_client.schema is not None
    text = fake_client.schema.fields["text"]
    assert text["enable_analyzer"] is True
    assert text["analyzer_params"] == {"type": "chinese"}
    assert fake_client.schema.functions[0].function_type == FunctionType.BM25
    assert set(fake_client.schema.fields) == {
        "id", "text", "dense_vector", "sparse_vector", "category",
        "content_type", "is_key_clause", "section_path",
    }
    assert fake_client.indexes is not None
    assert fake_client.indexes.indexes == [
        {"field_name": "dense_vector", "index_type": "AUTOINDEX", "metric_type": "COSINE"},
        {"field_name": "sparse_vector", "index_type": "SPARSE_INVERTED_INDEX", "metric_type": "BM25"},
    ]


def test_upsert_writes_metadata_and_returns_server_acknowledged_ids(store):
    item = KnowledgeUpsertItem(
        id=7,
        text="MEW-X100 功率参数",
        category="产品\\系列",
        content_type="manual",
        is_key_clause=True,
        section_path="产品 > MEW-X100",
    )

    assert store.upsert([item], [[0.1] * 1024]) == [7]
    assert store.client.last_upsert == [{
        "id": 7,
        "text": "MEW-X100 功率参数",
        "dense_vector": [0.1] * 1024,
        "category": "产品\\系列",
        "content_type": "manual",
        "is_key_clause": True,
        "section_path": "产品 > MEW-X100",
    }]


def test_reset_drops_existing_collection_and_recreates_required_schema():
    client = FakeMilvusClient(collection_exists=True)
    store = MilvusKnowledgeStore(
        "http://milvus:19530", "knowledge", 1024, client=client
    )

    store.reset()

    assert client.drop_count == 1
    assert client.create_count == 1
    assert client.collection_exists is True
    assert set(client.schema.fields) == {
        "id", "text", "dense_vector", "sparse_vector", "category",
        "content_type", "is_key_clause", "section_path",
    }


def test_filter_parameterizes_quotes_and_backslashes_without_raw_expression_input():
    expression, params = build_filter(KnowledgeFilter(
        category='产品 "X"\\系列', content_type="manual", is_key_clause=True,
    ))

    assert expression == "category == {category} and content_type == {content_type} and is_key_clause == {is_key_clause}"
    assert params == {
        "category": '产品 "X"\\系列',
        "content_type": "manual",
        "is_key_clause": True,
    }


def test_dense_search_uses_dense_vector_and_parameterized_filters(store):
    filters = KnowledgeFilter(category='产品 "X"\\系列', content_type="manual", is_key_clause=False)

    candidates = store.search([0.1] * 1024, request("dense", filters))

    assert [(candidate.id, candidate.text, candidate.score) for candidate in candidates] == [(7, "MEW-X100", 0.95)]
    args, kwargs = store.client.last_search
    assert args == ("knowledge",)
    assert kwargs == {
        "data": [[0.1] * 1024],
        "anns_field": "dense_vector",
        "limit": 50,
        "search_params": {"metric_type": "COSINE", "params": {}},
        "filter": "category == {category} and content_type == {content_type} and is_key_clause == {is_key_clause}",
        "filter_params": {"category": '产品 "X"\\系列', "content_type": "manual", "is_key_clause": False},
        "output_fields": ["text"],
    }


def test_bm25_search_uses_query_text_and_sparse_field(store):
    candidates = store.search([0.1] * 1024, request("bm25"))

    assert [(candidate.id, candidate.text, candidate.score) for candidate in candidates] == [(7, "MEW-X100", 0.95)]
    _args, kwargs = store.client.last_search
    assert kwargs["data"] == ["MEW-X100 功率 参数"]
    assert kwargs["anns_field"] == "sparse_vector"
    assert kwargs["search_params"] == {"metric_type": "BM25", "params": {}}
    assert kwargs["limit"] == 50
    assert kwargs["output_fields"] == ["text"]


def test_hybrid_uses_two_top_50_requests_and_rrf(store):
    search_request = KnowledgeSearchRequest(
        dense_query="MEW-X100 功率",
        bm25_query="MEW-X100 功率 参数",
        strategy="hybrid",
        dense_limit=50,
        bm25_limit=50,
        limit=10,
    )

    store.search([0.1] * 1024, search_request)

    dense, sparse = store.client.last_hybrid_requests
    assert dense.limit == 50
    assert sparse.limit == 50
    assert dense.anns_field == "dense_vector"
    assert sparse.anns_field == "sparse_vector"
    assert isinstance(store.client.last_ranker, RRFRanker)
    assert store.client.last_hybrid_limit == 10
    assert store.client.last_hybrid_output_fields == ["text"]


def test_hybrid_search_returns_empty_without_calling_milvus_when_collection_is_empty():
    client = FakeMilvusClient(collection_exists=True, row_count=0)
    store = MilvusKnowledgeStore("http://milvus:19530", "knowledge", 1024, client=client)

    assert store.search([0.1] * 1024, request("hybrid")) == []
    assert client.last_hybrid_requests is None


@pytest.mark.parametrize(
    ("strategy", "expected_limit"),
    [("dense", 50), ("bm25", 50), ("hybrid", 10), ("hybrid_rerank", 50)],
)
def test_search_limits_are_fixed_even_when_request_limits_are_overridden(
    store, strategy, expected_limit
):
    search_request = KnowledgeSearchRequest(
        dense_query="MEW-X100 功率",
        bm25_query="MEW-X100 功率 参数",
        strategy=strategy,
        dense_limit=1,
        bm25_limit=2,
        limit=3,
    )

    store.search([0.1] * 1024, search_request)

    if strategy in {"dense", "bm25"}:
        _args, kwargs = store.client.last_search
        assert kwargs["limit"] == expected_limit
    else:
        dense, sparse = store.client.last_hybrid_requests
        assert dense.limit == 50
        assert sparse.limit == 50
        assert store.client.last_hybrid_limit == expected_limit


def test_hybrid_sends_all_filters_to_both_ann_requests(store):
    filters = KnowledgeFilter(category="产品", content_type="manual", is_key_clause=True)

    store.search([0.1] * 1024, request("hybrid", filters))

    dense, sparse = store.client.last_hybrid_requests
    expected_expression, expected_params = build_filter(filters)
    assert dense.expr == sparse.expr == expected_expression
    assert dense.expr_params == sparse.expr_params == expected_params


def test_hybrid_rerank_returns_the_required_fused_candidate_pool(store):
    candidates = store.search([0.1] * 1024, request("hybrid_rerank"))

    assert [(candidate.id, candidate.text, candidate.score) for candidate in candidates] == [(8, "MEW-X100", 0.8)]
    assert store.client.last_hybrid_limit == 50


@pytest.mark.parametrize(
    "uri", ["C:/migration-backup/knowledge.db", "file:///tmp/knowledge.db", "knowledge.db"]
)
def test_store_rejects_local_lite_uri_forms(uri):
    client = FakeMilvusClient(collection_exists=True)

    with pytest.raises(ValueError, match="Standalone URI"):
        MilvusKnowledgeStore(uri, "knowledge", 1024, client=client)


def test_store_accepts_standalone_http_uri_with_injected_client():
    client = FakeMilvusClient(collection_exists=True)

    store = MilvusKnowledgeStore("https://milvus.example:19530", "knowledge", 1024, client=client)

    assert store.client is client


@pytest.mark.parametrize("uri", ["tcp://milvus.example:19530", "grpc://milvus.example:19530"])
def test_store_accepts_remote_tcp_and_grpc_uri_with_injected_client(uri):
    client = FakeMilvusClient(collection_exists=True)

    store = MilvusKnowledgeStore(uri, "knowledge", 1024, client=client)

    assert store.client is client


@pytest.mark.parametrize("uri", ["http://", "https://", "tcp://", "grpc://"])
def test_store_rejects_hostless_remote_uri(uri):
    client = FakeMilvusClient(collection_exists=True)

    with pytest.raises(ValueError, match="Standalone URI"):
        MilvusKnowledgeStore(uri, "knowledge", 1024, client=client)
