from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlparse

from pymilvus import (
    AnnSearchRequest,
    DataType,
    Function,
    FunctionType,
    MilvusClient,
    MilvusException,
    RRFRanker,
)

from knowledge_runtime.schemas import KnowledgeFilter, KnowledgeSearchRequest, KnowledgeUpsertItem


OUTPUT_FIELDS = ["text"]
DENSE_SEARCH_PARAMS = {"metric_type": "COSINE", "params": {}}
BM25_SEARCH_PARAMS = {"metric_type": "BM25", "params": {}}
DENSE_LIMIT = 50
BM25_LIMIT = 50
HYBRID_LEG_LIMIT = 50
HYBRID_LIMIT = 10
HYBRID_RERANK_LIMIT = 50


@dataclass(frozen=True)
class MilvusCandidate:
    id: int
    text: str
    score: float


def build_filter(filters: KnowledgeFilter) -> tuple[str, dict[str, object]]:
    values = {
        "category": filters.category,
        "content_type": filters.content_type,
        "is_key_clause": filters.is_key_clause,
    }
    params = {name: value for name, value in values.items() if value is not None}
    expression = " and ".join(f"{name} == {{{name}}}" for name in params)
    return expression, params


def _validate_standalone_uri(uri: str) -> None:
    parsed = urlparse(uri)
    try:
        hostname = parsed.hostname
    except ValueError:
        hostname = None
    if (
        parsed.scheme.lower() not in {"http", "https", "tcp", "grpc"}
        or not hostname
        or parsed.path.lower().endswith(".db")
    ):
        raise ValueError("Milvus Standalone URI must be a remote HTTP(S)/TCP/GRPC endpoint")


class MilvusKnowledgeStore:
    def __init__(
        self,
        uri: str,
        collection: str,
        dimension: int,
        client: MilvusClient | None = None,
    ):
        _validate_standalone_uri(uri)
        self.collection = collection
        self.dimension = dimension
        self.client = client or MilvusClient(uri)
        if not self.client.has_collection(collection):
            self._create_collection()
        self.client.load_collection(collection)

    def _create_collection(self) -> None:
        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id", DataType.INT64, is_primary=True)
        schema.add_field(
            "text",
            DataType.VARCHAR,
            max_length=65535,
            enable_analyzer=True,
            analyzer_params={"type": "chinese"},
        )
        schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=self.dimension)
        schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
        schema.add_field("category", DataType.VARCHAR, max_length=512)
        schema.add_field("content_type", DataType.VARCHAR, max_length=128, nullable=True)
        schema.add_field("is_key_clause", DataType.BOOL)
        schema.add_field("section_path", DataType.VARCHAR, max_length=2048, nullable=True)
        schema.add_function(
            Function(
                name="bm25",
                function_type=FunctionType.BM25,
                input_field_names="text",
                output_field_names="sparse_vector",
            )
        )
        indexes = self.client.prepare_index_params()
        indexes.add_index("dense_vector", index_type="AUTOINDEX", metric_type="COSINE")
        indexes.add_index(
            "sparse_vector", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25"
        )
        self.client.create_collection(
            self.collection, schema=schema, index_params=indexes
        )

    def reset(self) -> None:
        if self.client.has_collection(self.collection):
            self.client.drop_collection(self.collection)
        self._create_collection()
        self.client.load_collection(self.collection)

    def upsert(
        self, items: list[KnowledgeUpsertItem], dense_vectors: list[list[float]]
    ) -> list[int]:
        data = [
            {
                "id": item.id,
                "text": item.text,
                "dense_vector": dense_vector,
                "category": item.category,
                "content_type": item.content_type,
                "is_key_clause": item.is_key_clause,
                "section_path": item.section_path,
            }
            for item, dense_vector in zip(items, dense_vectors, strict=True)
        ]
        result = self.client.upsert(self.collection, data)
        return [int(item_id) for item_id in result["ids"]]

    def delete(self, ids: list[int]) -> int:
        result = self.client.delete(self.collection, ids=ids)
        return int(result["delete_count"])

    def search(
        self, dense_vector: list[float], request: KnowledgeSearchRequest
    ) -> list[MilvusCandidate]:
        expression, params = build_filter(request.filters)
        if request.strategy == "dense":
            rows = self.client.search(
                self.collection,
                data=[dense_vector],
                anns_field="dense_vector",
                limit=DENSE_LIMIT,
                search_params=DENSE_SEARCH_PARAMS,
                filter=expression,
                filter_params=params,
                output_fields=OUTPUT_FIELDS,
            )[0]
        elif request.strategy == "bm25":
            rows = self.client.search(
                self.collection,
                data=[request.bm25_query],
                anns_field="sparse_vector",
                limit=BM25_LIMIT,
                search_params=BM25_SEARCH_PARAMS,
                filter=expression,
                filter_params=params,
                output_fields=OUTPUT_FIELDS,
            )[0]
        else:
            try:
                rows = self.client.hybrid_search(
                    self.collection,
                    [
                        AnnSearchRequest(
                            data=[dense_vector],
                            anns_field="dense_vector",
                            param=DENSE_SEARCH_PARAMS,
                            limit=HYBRID_LEG_LIMIT,
                            expr=expression,
                            expr_params=params,
                        ),
                        AnnSearchRequest(
                            data=[request.bm25_query],
                            anns_field="sparse_vector",
                            param=BM25_SEARCH_PARAMS,
                            limit=HYBRID_LEG_LIMIT,
                            expr=expression,
                            expr_params=params,
                        ),
                    ],
                    RRFRanker(),
                    limit=(
                        HYBRID_RERANK_LIMIT
                        if request.strategy == "hybrid_rerank"
                        else HYBRID_LIMIT
                    ),
                    output_fields=OUTPUT_FIELDS,
                )[0]
            except MilvusException as exc:
                # Milvus 3.0 reports this for an empty collection instead of
                # returning an empty result set. Treat it as no evidence.
                if "unsupported ID type" not in str(exc):
                    raise
                rows = []
        return [
            MilvusCandidate(id=int(row["id"]), text=str(row["text"]), score=float(row["distance"]))
            for row in rows
        ]

    def row_count(self) -> int:
        return int(self.client.get_collection_stats(self.collection)["row_count"])

    def close(self) -> None:
        self.client.close()
