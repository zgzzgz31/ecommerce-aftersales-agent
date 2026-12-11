from __future__ import annotations

from numbers import Real
from difflib import SequenceMatcher
import re

from FlagEmbedding import FlagReranker

from knowledge_runtime.schemas import SearchHit
from knowledge_runtime.vector_store import MilvusCandidate

# Keep the runtime module timestamp ahead of stale bytecode after hot restarts.


class BgeReranker:
    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str = "cpu",
        batch_size: int = 4,
        *,
        model=None,
    ) -> None:
        self.batch_size = batch_size
        self.model = model or FlagReranker(
            model_name,
            devices=device,
            use_fp16=device.startswith("cuda"),
        )

    def rerank(
        self, query: str, candidates: list[MilvusCandidate], top_k: int
    ) -> list[SearchHit]:
        if not candidates or top_k <= 0:
            return []

        pairs = [[query, candidate.text] for candidate in candidates]
        raw_scores = self.model.compute_score(
            pairs,
            batch_size=self.batch_size,
            normalize=True,
        )
        scores = [raw_scores] if isinstance(raw_scores, Real) else list(raw_scores)
        if len(scores) != len(candidates):
            raise RuntimeError(
                f"reranker returned {len(scores)} scores for {len(candidates)} candidates"
            )

        ranked = sorted(
            zip(candidates, scores, strict=True),
            key=lambda item: (
                _faq_question_similarity(query, item[0].text) > 0.65,
                float(item[1]),
            ),
            reverse=True,
        )
        return [
            SearchHit(id=candidate.id, score=float(score))
            for candidate, score in ranked[:top_k]
        ]


def _faq_question_similarity(query: str, text: str) -> float:
    """Protect an exact FAQ question from an anomalous cross-encoder score.

    The reranker remains the primary signal.  This deterministic guard only
    promotes a candidate when its explicit ``问题`` field is strongly similar
    to the query, which is important for short Chinese FAQ questions.
    """
    match = re.search(r"\u95ee\u9898\uff1a([^\n]+)", text)
    question = match.group(1) if match else text
    normalize = lambda value: re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]+", "", value).lower()
    left, right = normalize(query), normalize(question)
    if not left or not right:
        return 0.0
    sequence_score = SequenceMatcher(None, left, right).ratio()
    containment_score = (
        len(right) / len(left)
        if right in left
        else len(left) / len(right)
        if left in right
        else 0.0
    )
    return max(sequence_score, containment_score)
