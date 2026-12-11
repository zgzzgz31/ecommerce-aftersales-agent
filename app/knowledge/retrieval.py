"""Structured retrieval over authoritative knowledge chunks."""

from sqlalchemy.ext.asyncio import AsyncSession

from app.knowledge.query_understanding import QueryUnderstandingService
from app.knowledge.runtime_client import KnowledgeRuntimeUnavailable
from app.knowledge.schemas import KnowledgeEvidence, KnowledgeToolResult
from app.repositories.knowledge_repo import KnowledgeRepository
from knowledge_runtime.schemas import (
    KnowledgeFilter,
    KnowledgeSearchRequest,
    RetrievalStrategy,
)
from difflib import SequenceMatcher
import logging
import re

logger = logging.getLogger(__name__)


def _bm25_query(raw_query: str, canonical_query: str, synonyms: tuple[str, ...]) -> str:
    parts: list[str] = []
    for value in (raw_query, canonical_query, *synonyms):
        normalized = " ".join(value.split())
        if normalized and normalized not in parts:
            parts.append(normalized)
    return " ".join(parts)


def _question_similarity(query: str, question: str) -> float:
    normalize = lambda value: re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]+", "", value).lower()
    left, right = normalize(query), normalize(question)
    if not left or not right:
        return 0.0
    if left in right or right in left:
        return min(len(left), len(right)) / max(len(left), len(right))
    return SequenceMatcher(None, left, right).ratio()


class RetrievalService:
    def __init__(
        self,
        session: AsyncSession,
        runtime,
        understanding: QueryUnderstandingService,
        dense_top_k: int,
        bm25_top_k: int,
        top_k: int,
        min_score: float,
    ):
        self.session = session
        self.runtime = runtime
        self.understanding = understanding
        self.dense_top_k = dense_top_k
        self.bm25_top_k = bm25_top_k
        self.top_k = top_k
        self.min_score = min_score

    async def query(
        self, raw_query: str, strategy: RetrievalStrategy = "hybrid_rerank"
    ) -> KnowledgeToolResult:
        repository = KnowledgeRepository(self.session)
        normalized_raw = " ".join(raw_query.split())
        if not normalized_raw:
            return KnowledgeToolResult(
                status="low_confidence",
                canonical_query="",
                reason="empty_query",
            )

        allowed = await repository.list_filter_values()
        understood = await self.understanding.understand(raw_query, allowed)
        request = KnowledgeSearchRequest(
            dense_query=understood.canonical_query,
            bm25_query=_bm25_query(
                raw_query, understood.canonical_query, understood.synonyms
            ),
            strategy=strategy,
            filters=understood.filters,
            dense_limit=self.dense_top_k,
            bm25_limit=self.bm25_top_k,
            limit=self.top_k,
        )
        try:
            hits = await self.runtime.search(request)
            has_filters = any(
                value is not None
                for value in request.filters.model_dump().values()
            )
            # Model-inferred categories are hints, not authoritative scope.
            # A nonempty list of unrelated specs used to suppress the policy
            # answer forever. Retry once when that list fails the same score
            # gate as the original query, while preserving explicit scope.
            explicit_scope = bool(
                request.filters.category
                and request.filters.category in raw_query
            ) or any(label in raw_query for label in ('只查', '仅在', '仅查', '限定', '仅限'))
            weak_hits = (not hits or (
                strategy == 'hybrid_rerank'
                and max(hit.score for hit in hits) < self.min_score
            ))
            if weak_hits and has_filters and not explicit_scope:
                logger.info('knowledge_filter_fallback filters=%s filtered_count=%s',
                            request.filters.model_dump(exclude_none=True), len(hits))
                hits = await self.runtime.search(
                    request.model_copy(update={"filters": KnowledgeFilter()})
                )
        except KnowledgeRuntimeUnavailable:
            return KnowledgeToolResult(
                status="unavailable",
                canonical_query=understood.canonical_query,
                reason="knowledge_runtime_unavailable",
            )

        if not hits:
            return KnowledgeToolResult(
                status="low_confidence",
                canonical_query=understood.canonical_query,
                reason="no_candidates",
            )
        rows = await repository.get_done_by_ids([hit.id for hit in hits])
        authoritative_hits = [hit for hit in hits if hit.id in rows]
        if not authoritative_hits:
            return KnowledgeToolResult(
                status="low_confidence",
                canonical_query=understood.canonical_query,
                reason="no_authoritative_evidence",
            )
        if strategy == "hybrid_rerank":
            faq_match = max(
                authoritative_hits,
                key=lambda hit: _question_similarity(
                    understood.canonical_query, rows[hit.id].questions
                ),
                default=None,
            )
            if faq_match is not None and _question_similarity(
                understood.canonical_query, rows[faq_match.id].questions
            ) >= 0.65:
                authoritative_hits = [
                    faq_match,
                    *[hit for hit in authoritative_hits if hit.id != faq_match.id],
                ]
        evidence = [
            KnowledgeEvidence(
                citation=citation,
                chunk_id=hit.id,
                score=hit.score,
                section_path=rows[hit.id].section_path,
                content_type=rows[hit.id].content_type,
                question=rows[hit.id].questions,
                answer=rows[hit.id].answer,
            )
            for citation, hit in enumerate(authoritative_hits, start=1)
        ]
        if strategy == "hybrid_rerank" and authoritative_hits[0].score < self.min_score:
            return KnowledgeToolResult(
                status="low_confidence",
                canonical_query=understood.canonical_query,
                reason="rerank_score_below_threshold",
                evidence=evidence,
            )
        return KnowledgeToolResult(
            status="ok",
            canonical_query=understood.canonical_query,
            evidence=evidence,
        )
