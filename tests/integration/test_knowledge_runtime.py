from fastapi.testclient import TestClient

from knowledge_runtime.main import create_app
from knowledge_runtime.schemas import KnowledgeUpsertItem
from knowledge_runtime.service import KnowledgeRuntimeService
from knowledge_runtime.vector_store import MilvusCandidate


class FakeEmbedder:
    name = "fake"
    dimension = 2

    def encode(self, texts: list[str]) -> list[list[float]]:
        return [[0.99, 0.01] for _ in texts]


class FakeStore:
    collection = "knowledge"

    def __init__(self) -> None:
        self.items: dict[int, KnowledgeUpsertItem] = {}
        self.last_request = None

    def upsert(self, items, _vectors):
        self.items.update({item.id: item for item in items})
        return [item.id for item in items]

    def search(self, _vector, request):
        self.last_request = request
        return [
            MilvusCandidate(id=item.id, text=item.text, score=0.95)
            for item in self.items.values()
        ]

    def delete(self, ids):
        deleted = sum(item_id in self.items for item_id in ids)
        for item_id in ids:
            self.items.pop(item_id, None)
        return deleted

    def reset(self):
        self.items.clear()

    def close(self):
        pass


class FakeReranker:
    def rerank(self, _query, candidates, top_k):
        return candidates[:top_k]


def test_runtime_upsert_structured_search_delete_and_health():
    store = FakeStore()
    app = create_app(
        lambda: KnowledgeRuntimeService(FakeEmbedder(), store, FakeReranker())
    )

    with TestClient(app) as client:
        assert client.get("/health").json() == {
            "status": "ok",
            "model": "fake",
            "dimension": 2,
            "collection": "knowledge",
        }
        item = {
            "id": 42,
            "text": "运费说明",
            "category": "shipping",
            "content_type": "policy",
            "is_key_clause": True,
            "section_path": "配送 > 运费",
        }
        assert client.post(
            "/v1/knowledge/upsert", json={"items": [item]}
        ).json() == {"ids": [42]}

        duplicate = client.post(
            "/v1/knowledge/upsert", json={"items": [item, item]}
        )
        assert duplicate.status_code == 422

        payload = {
            "dense_query": "邮费是多少",
            "bm25_query": "邮费 运费",
            "strategy": "hybrid",
            "filters": {"category": "shipping"},
            "dense_limit": 50,
            "bm25_limit": 50,
            "limit": 10,
        }
        assert client.post("/v1/knowledge/search", json=payload).json() == {
            "hits": [{"id": 42, "score": 0.95}]
        }
        assert store.last_request.model_dump(exclude_none=True) == payload

        assert client.post(
            "/v1/knowledge/delete", json={"ids": [42]}
        ).json() == {"delete_count": 1}
        assert client.post(
            "/v1/knowledge/search", json=payload
        ).json() == {"hits": []}
        assert client.post(
            "/v1/knowledge/delete", json={"ids": [0]}
        ).status_code == 422

        store.items[999] = KnowledgeUpsertItem(**{**item, "id": 999})
        assert client.post("/v1/knowledge/reset").json() == {"status": "reset"}
        assert store.items == {}
