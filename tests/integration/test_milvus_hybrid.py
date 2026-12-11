from __future__ import annotations

from uuid import uuid4

import pytest
from pymilvus import MilvusClient

from knowledge_runtime.schemas import KnowledgeFilter, KnowledgeSearchRequest, KnowledgeUpsertItem
from knowledge_runtime.vector_store import MilvusKnowledgeStore


@pytest.mark.external
def test_native_chinese_bm25_filters_and_upsert_are_idempotent():
    collection = f"test_hybrid_{uuid4().hex}"
    client = MilvusClient("http://127.0.0.1:19530")
    store = MilvusKnowledgeStore(
        "http://127.0.0.1:19530", collection, 2, client=client
    )
    target = KnowledgeUpsertItem(
        id=101,
        text="MEW-X100 功率参数为 100W",
        category='target "quoted"\\path',
        content_type="manual",
        is_key_clause=True,
        section_path="产品 > MEW-X100",
    )
    near_neighbor = KnowledgeUpsertItem(
        id=102,
        text="MEW-X200 功率参数为 200W",
        category="nearby",
        content_type="manual",
        is_key_clause=False,
        section_path="产品 > MEW-X200",
    )

    try:
        vectors = [[1.0, 0.0], [0.999, 0.01]]
        assert store.upsert([target, near_neighbor], vectors) == [101, 102]
        assert store.upsert([target, near_neighbor], vectors) == [101, 102]
        client.flush(collection)

        exact = store.search(
            [0.999, 0.01],
            KnowledgeSearchRequest(
                dense_query="MEW-X100 功率",
                bm25_query="MEW-X100 功率",
                strategy="bm25",
            ),
        )
        assert exact[0].id == 101

        filtered = store.search(
            [0.999, 0.01],
            KnowledgeSearchRequest(
                dense_query="MEW-X100 功率",
                bm25_query="MEW-X100 功率",
                strategy="bm25",
                filters=KnowledgeFilter(category='target "quoted"\\path'),
            ),
        )
        assert [candidate.id for candidate in filtered] == [101]

        removed = store.search(
            [0.999, 0.01],
            KnowledgeSearchRequest(
                dense_query="MEW-X100 功率",
                bm25_query="MEW-X100 功率",
                strategy="bm25",
                filters=KnowledgeFilter(category="nearby"),
            ),
        )
        assert 101 not in [candidate.id for candidate in removed]

        rows = client.query(collection, filter="", limit=10, output_fields=["id"])
        assert sorted(row["id"] for row in rows) == [101, 102]

        store.reset()
        assert store.upsert([target], [[1.0, 0.0]]) == [101]
        client.flush(collection)
        rebuilt = client.query(collection, filter="", limit=10, output_fields=["id"])
        assert [row["id"] for row in rebuilt] == [101]
    finally:
        client.drop_collection(collection)
        client.close()
