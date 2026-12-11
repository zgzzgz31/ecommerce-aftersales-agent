from unittest.mock import Mock

import pytest

from knowledge_runtime.reranker import BgeReranker
from knowledge_runtime.schemas import KnowledgeSearchRequest, KnowledgeUpsertItem
from knowledge_runtime.service import KnowledgeRuntimeService
from knowledge_runtime.vector_store import MilvusCandidate


def item(item_id: int, text: str) -> KnowledgeUpsertItem:
    return KnowledgeUpsertItem(
        id=item_id,
        text=text,
        category="shipping",
        content_type=None,
        is_key_clause=False,
        section_path=None,
    )


class NoOpEmbedder:
    def encode(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]


class NoOpStore:
    def __init__(self) -> None:
        self.upserted_items = None
        self.reset_count = 0

    def upsert(self, items, vectors):
        self.upserted_items = items
        return [entry.id for entry in items]

    def delete(self, ids: list[int]) -> int:
        return len(ids)

    def reset(self) -> None:
        self.reset_count += 1

    def search(self, _vector, _request) -> list[MilvusCandidate]:
        return [MilvusCandidate(id=7, text="shipping", score=0.8)]


class ReorderedStore(NoOpStore):
    def upsert(self, items, vectors):
        return list(reversed([entry.id for entry in items]))


class FiftyCandidateStore(NoOpStore):
    def search(self, _vector, _request) -> list[MilvusCandidate]:
        return [
            MilvusCandidate(id=index, text=f"candidate {index}", score=1.0)
            for index in range(50)
        ]


class FakeRerankerModel:
    def __init__(self) -> None:
        self.pairs = None
        self.batch_size = None
        self.normalize = None

    def compute_score(self, pairs, *, batch_size, normalize):
        self.pairs = pairs
        self.batch_size = batch_size
        self.normalize = normalize
        return [float(index) / 20 for index in range(len(pairs))]


def search_request(strategy: str = "hybrid") -> KnowledgeSearchRequest:
    return KnowledgeSearchRequest(
        dense_query="运费",
        bm25_query="运费 邮费",
        strategy=strategy,
    )


def test_reranker_returns_top_ten_in_descending_normalized_score():
    model = FakeRerankerModel()
    candidates = [
        MilvusCandidate(id=index, text=f"candidate {index}", score=float(index))
        for index in range(12)
    ]

    hits = BgeReranker(model=model, batch_size=4).rerank(
        "MEW-X100 功率", candidates, 10
    )

    assert len(hits) == 10
    assert [hit.score for hit in hits] == sorted(
        [hit.score for hit in hits], reverse=True
    )
    assert [hit.id for hit in hits] == list(range(11, 1, -1))
    assert model.pairs[0] == ["MEW-X100 功率", "candidate 0"]
    assert model.batch_size == 4
    assert model.normalize is True


def test_reranker_protects_exact_faq_question_when_model_score_is_anomalous():
    class AnomalousModel:
        def compute_score(self, pairs, *, batch_size, normalize):
            del batch_size, normalize
            return [0.01 if "客服工作时间" in pair[1] else 0.90 for pair in pairs]

    candidates = [
        MilvusCandidate(
            id=11,
            text="分类：商品与会员服务\n问题：客服工作时间？\n答案：工作日 9:00-22:00。",
            score=0.9,
        ),
        MilvusCandidate(
            id=12,
            text="分类：商品与会员服务\n问题：如何联系客服？\n答案：通过客服中心咨询。",
            score=0.8,
        ),
    ]

    hits = BgeReranker(model=AnomalousModel()).rerank("客服工作时间是多少", candidates, 2)

    assert [hit.id for hit in hits] == [11, 12]


def test_non_rerank_strategy_does_not_call_model():
    reranker = Mock()
    service = KnowledgeRuntimeService(NoOpEmbedder(), NoOpStore(), reranker)

    hits = service.search(search_request("hybrid"))

    reranker.rerank.assert_not_called()
    assert [(hit.id, hit.score) for hit in hits] == [(7, 0.8)]


@pytest.mark.parametrize("strategy", ["dense", "bm25"])
def test_direct_strategy_returns_top_ten_from_fifty_candidates(strategy):
    service = KnowledgeRuntimeService(NoOpEmbedder(), FiftyCandidateStore(), Mock())

    hits = service.search(search_request(strategy))

    assert [hit.id for hit in hits] == list(range(10))


def test_hybrid_rerank_strategy_calls_model_with_fixed_top_ten():
    reranker = Mock()
    reranker.rerank.return_value = []
    store = NoOpStore()
    service = KnowledgeRuntimeService(NoOpEmbedder(), store, reranker)
    request = search_request("hybrid_rerank").model_copy(update={"limit": 3})

    assert service.search(request) == []

    reranker.rerank.assert_called_once()
    query, candidates, top_k = reranker.rerank.call_args.args
    assert query == "运费"
    assert [(candidate.id, candidate.score) for candidate in candidates] == [(7, 0.8)]
    assert top_k == 10


def test_delete_is_idempotent_and_does_not_load_the_embedder():
    class FailingEmbedder:
        def encode(self, texts):
            raise AssertionError("deleting vectors must not load embeddings")

    service = KnowledgeRuntimeService(FailingEmbedder(), NoOpStore(), Mock())

    assert service.delete([8, 7, 8]) == 2


def test_reset_recreates_store_without_loading_embedder():
    class FailingEmbedder:
        def encode(self, texts):
            raise AssertionError("resetting the collection must not load embeddings")

    store = NoOpStore()
    service = KnowledgeRuntimeService(FailingEmbedder(), store, Mock())

    service.reset()

    assert store.reset_count == 1


def test_upsert_passes_complete_items_and_rejects_duplicate_request_ids():
    store = NoOpStore()
    service = KnowledgeRuntimeService(NoOpEmbedder(), store, Mock())
    first = item(7, "shipping")

    assert service.upsert([first]) == [7]
    assert store.upserted_items == [first]

    with pytest.raises(ValueError, match="duplicate"):
        service.upsert([item(7, "shipping"), item(7, "shipping again")])


def test_upsert_rejects_inexact_milvus_acknowledgement():
    service = KnowledgeRuntimeService(NoOpEmbedder(), ReorderedStore(), Mock())

    with pytest.raises(RuntimeError, match="acknowledged"):
        service.upsert([item(7, "shipping"), item(8, "returns")])
