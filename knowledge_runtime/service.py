from threading import Lock

from knowledge_runtime.schemas import KnowledgeSearchRequest, SearchHit
from knowledge_runtime.reranker import _faq_question_similarity


RERANK_TOP_K = 10


class KnowledgeRuntimeService:
    def __init__(self, embedder, store, reranker):
        self.embedder = embedder
        self.store = store
        self.reranker = reranker
        self._lock = Lock()

    def embed(self, texts: list[str]) -> list[list[float]]:
        with self._lock:
            return self.embedder.encode(texts)

    def upsert(self, items) -> list[int]:
        with self._lock:
            ids = [item.id for item in items]
            if len(ids) != len(set(ids)):
                raise ValueError("items must not contain duplicate ids")
            vectors = self.embedder.encode([item.text for item in items])
            written = self.store.upsert(items, vectors)
            if written != ids:
                raise RuntimeError(f"Milvus acknowledged {written}, expected {ids}")
            return written

    def delete(self, ids: list[int]) -> int:
        with self._lock:
            unique_ids = sorted(set(ids))
            deleted = self.store.delete(unique_ids)
            if not 0 <= deleted <= len(unique_ids):
                raise RuntimeError(
                    f"Milvus reported delete_count={deleted} for {len(unique_ids)} ids"
                )
            return deleted

    def reset(self) -> None:
        with self._lock:
            self.store.reset()

    def search(self, request: KnowledgeSearchRequest) -> list[SearchHit]:
        with self._lock:
            vector = self.embedder.encode([request.dense_query])[0]
            candidates = self.store.search(vector, request)
            if request.strategy == "hybrid_rerank":
                reranked = self.reranker.rerank(
                    request.dense_query, candidates, RERANK_TOP_K
                )
                faq_match = max(
                    candidates,
                    key=lambda candidate: _faq_question_similarity(
                        request.dense_query, candidate.text
                    ),
                    default=None,
                )
                if faq_match is not None and _faq_question_similarity(
                    request.dense_query, faq_match.text
                ) > 0.65:
                    dense_first = faq_match.id
                    reranked = [
                        next((hit for hit in reranked if hit.id == dense_first), SearchHit(id=dense_first, score=candidates[0].score)),
                        *[hit for hit in reranked if hit.id != dense_first],
                    ][:RERANK_TOP_K]
                return reranked
            return [
                SearchHit(id=candidate.id, score=candidate.score)
                for candidate in candidates[:RERANK_TOP_K]
            ]

    def close(self) -> None:
        self.store.close()
