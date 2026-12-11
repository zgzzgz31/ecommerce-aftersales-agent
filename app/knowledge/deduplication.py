"""Global exact/semantic deduplication for extracted dialogue knowledge."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import logging
from typing import Any, Iterable

from langchain_openai import ChatOpenAI
import numpy as np

from app.config import settings
from app.knowledge.privacy import contains_pii
from app.knowledge.schemas import CanonicalQa
from app.knowledge.text import format_embedding_text, normalize_space
from app.prompts.knowledge_merge_prompt import get_knowledge_merge_prompt
from app.repositories.knowledge_repo import KnowledgeRepository


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class NormalizedQa:
    category: str
    questions: list[str]
    answer: str


@dataclass(frozen=True)
class DedupeStats:
    staging: int = 0
    groups: int = 0
    created: int = 0
    updated: int = 0
    conflicts: int = 0
    kept: int = 0
    discarded: int = 0


@dataclass(frozen=True)
class _EmbeddableQa:
    category: str
    questions: str
    answer: str


@dataclass(frozen=True)
class _SourceCandidate:
    qa: NormalizedQa
    staging_id: int | None = None
    existing_id: int | None = None


@dataclass(frozen=True)
class _MergeDecision:
    staging_ids: tuple[int, ...]
    existing_ids: tuple[int, ...]
    canonical: CanonicalQa | None
    rejection_reason: str | None = None


class MergeConfigurationError(RuntimeError):
    """Raised when canonical merging is configured with a non-fixed model."""


class CanonicalPrivacyError(ValueError):
    """Raised without response text when a canonical merge contains PII."""


def _questions_from(item: Any) -> Iterable[str]:
    if hasattr(item, "question"):
        return [item.question]
    questions = item.questions
    if isinstance(questions, str):
        return questions.splitlines()
    return questions


def normalize_qa(item: Any) -> NormalizedQa:
    questions = list(
        dict.fromkeys(
            normalized
            for question in _questions_from(item)
            if (normalized := normalize_space(question))
        )
    )
    category = normalize_space(item.category)
    answer = normalize_space(item.answer)
    if not category or not questions or not answer:
        raise ValueError("canonical QA requires category, questions, and answer")
    return NormalizedQa(category=category, questions=questions, answer=answer)


def content_fingerprint(item: NormalizedQa) -> str:
    normalized = normalize_qa(item)
    payload = "\x1f".join(
        [
            normalized.category,
            "\x1e".join(sorted(normalized.questions)),
            normalized.answer,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def semantic_groups(vectors: np.ndarray, threshold: float) -> list[list[int]]:
    values = np.asarray(vectors, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("embedding vectors must be a two-dimensional array")
    if not -1.0 <= threshold <= 1.0:
        raise ValueError("cosine threshold must be between -1 and 1")
    if not len(values):
        return []

    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("embedding vectors contain a zero-length row")
    normalized = values / norms
    similarities = normalized @ normalized.T

    parents = list(range(len(normalized)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parents[max(left_root, right_root)] = min(left_root, right_root)

    for left in range(len(normalized)):
        for right in range(left + 1, len(normalized)):
            if similarities[left, right] >= threshold:
                union(left, right)

    components: dict[int, list[int]] = {}
    for index in range(len(normalized)):
        components.setdefault(find(index), []).append(index)
    return sorted(components.values(), key=lambda group: group[0])


def _embedding_text(item: NormalizedQa) -> str:
    return format_embedding_text(
        _EmbeddableQa(
            category=item.category,
            questions="\n".join(item.questions),
            answer=item.answer,
        )
    )


async def dedupe_groups(
    items: list[Any],
    runtime_client,
    threshold: float,
    batch_size: int,
) -> list[list[int]]:
    if batch_size <= 0:
        raise ValueError("embedding batch size must be positive")
    normalized_items = [normalize_qa(item) for item in items]
    exact_buckets: dict[str, list[int]] = {}
    representatives: list[NormalizedQa] = []
    bucket_indexes: dict[str, int] = {}
    for index, item in enumerate(normalized_items):
        fingerprint = content_fingerprint(item)
        if fingerprint not in exact_buckets:
            exact_buckets[fingerprint] = []
            bucket_indexes[fingerprint] = len(representatives)
            representatives.append(item)
        exact_buckets[fingerprint].append(index)
    if not representatives:
        return []

    vectors: list[list[float]] = []
    texts = [_embedding_text(item) for item in representatives]
    for offset in range(0, len(texts), batch_size):
        response = await runtime_client.embed(texts[offset : offset + batch_size])
        expected_count = min(batch_size, len(texts) - offset)
        if len(response.vectors) != expected_count:
            raise ValueError("embedding response count does not match request")
        vectors.extend(response.vectors)

    representative_groups = semantic_groups(np.asarray(vectors), threshold)
    indexes_by_representative = [
        exact_buckets[fingerprint]
        for fingerprint, _ in sorted(
            bucket_indexes.items(), key=lambda entry: entry[1]
        )
    ]
    groups = [
        sorted(
            original_index
            for representative_index in group
            for original_index in indexes_by_representative[representative_index]
        )
        for group in representative_groups
    ]
    return sorted(groups, key=lambda group: group[0])


class DialogueCanonicalMerger:
    def __init__(self, model: ChatOpenAI | None = None):
        if settings.extraction_model != "deepseek-flash":
            raise MergeConfigurationError(
                "canonical merge requires extraction_model='deepseek-flash'"
            )
        if model is not None:
            model_name = getattr(model, "model_name", None)
            base_url = getattr(model, "openai_api_base", None) or getattr(
                model, "base_url", None
            )
            if (
                model_name != "deepseek-flash"
                or base_url is None
                or str(base_url).rstrip("/")
                != settings.openai_api_base.rstrip("/")
            ):
                raise MergeConfigurationError(
                    "injected merge model must be verifiable as deepseek-flash "
                    "at the configured base URL"
                )
        base = model or ChatOpenAI(
            model=settings.extraction_model,
            temperature=0.0,
            base_url=settings.openai_api_base,
            api_key=settings.openai_api_key,
        )
        self.chain = get_knowledge_merge_prompt() | base.with_structured_output(
            CanonicalQa, method="json_mode"
        )

    async def merge(self, items: list[NormalizedQa]) -> CanonicalQa:
        payload = [
            {
                "category": item.category,
                "questions": item.questions,
                "answer": item.answer,
            }
            for item in items
        ]
        result = await self.chain.ainvoke(
            {"candidates_json": json.dumps(payload, ensure_ascii=False)}
        )
        if contains_pii(result.model_dump_json()):
            raise CanonicalPrivacyError("canonical_merge_contains_pii")
        if result.conflict:
            return result

        supported_questions = list(
            dict.fromkeys(question for item in items for question in item.questions)
        )
        if result.category not in {item.category for item in items}:
            raise ValueError("canonical category is not supported by the candidates")
        return result.model_copy(update={"questions": supported_questions})


class DialogueDeduplicator:
    def __init__(
        self,
        session_factory,
        runtime_client,
        merger,
        threshold: float | None = None,
        embedding_batch_size: int | None = None,
    ):
        self.session_factory = session_factory
        self.runtime_client = runtime_client
        self.merger = merger
        self.threshold = (
            settings.knowledge_dedupe_threshold if threshold is None else threshold
        )
        self.embedding_batch_size = (
            embedding_batch_size or settings.knowledge_vectorize_batch_size
        )

    async def run(self, batch_no: str | None = None) -> DedupeStats:
        async with self.session_factory() as session:
            repository = KnowledgeRepository(session)
            staging_rows = await repository.list_extracted_staging(batch_no)
            if not staging_rows:
                return DedupeStats()
            existing_rows = await repository.list_dialogue_qa()

        candidates = [
            _SourceCandidate(normalize_qa(row), staging_id=row.id)
            for row in staging_rows
        ] + [
            _SourceCandidate(normalize_qa(row), existing_id=row.id)
            for row in existing_rows
        ]
        grouped_indexes = await dedupe_groups(
            [candidate.qa for candidate in candidates],
            self.runtime_client,
            self.threshold,
            self.embedding_batch_size,
        )

        decisions: list[_MergeDecision] = []
        for indexes in grouped_indexes:
            grouped = [candidates[index] for index in indexes]
            staging_ids = tuple(
                sorted(
                    candidate.staging_id
                    for candidate in grouped
                    if candidate.staging_id is not None
                )
            )
            if not staging_ids:
                continue
            existing_ids = tuple(
                sorted(
                    candidate.existing_id
                    for candidate in grouped
                    if candidate.existing_id is not None
                )
            )
            unique_items = list(
                {
                    content_fingerprint(candidate.qa): candidate.qa
                    for candidate in grouped
                }.values()
            )
            try:
                canonical = await self.merger.merge(unique_items)
            except CanonicalPrivacyError:
                canonical = None
            rejection_reason = None
            if canonical is None or contains_pii(canonical.model_dump_json()):
                rejection_reason = "discarded_pii"
            elif canonical.conflict:
                rejection_reason = "discarded_conflict"
            decisions.append(
                _MergeDecision(staging_ids, existing_ids, canonical, rejection_reason)
            )

        created = 0
        updated = 0
        conflicts = 0
        kept = 0
        discarded = 0
        redundant_existing_ids = sorted(
            {
                existing_id
                for decision in decisions
                if decision.rejection_reason is None
                for existing_id in decision.existing_ids[1:]
            }
        )
        # Runtime deletion comes first so a runtime failure cannot commit a SQL
        # decision. It is idempotent: a later SQL rollback leaves staging rows
        # extracted, and the retry may safely delete the same absent vectors.
        if redundant_existing_ids:
            await self.runtime_client.delete(redundant_existing_ids)

        async with self.session_factory() as session:
            async with session.begin():
                repository = KnowledgeRepository(session)
                for decision in decisions:
                    if decision.rejection_reason is not None:
                        await repository.set_staging_outcomes(
                            kept_id=None,
                            discarded_ids=list(decision.staging_ids),
                        )
                        conflicts += int(decision.rejection_reason == "discarded_conflict")
                        discarded += len(decision.staging_ids)
                        continue

                    canonical = normalize_qa(decision.canonical)
                    if decision.existing_ids:
                        did_update = await repository.update_dialogue_qa(
                            decision.existing_ids[0],
                            canonical.category,
                            "\n".join(canonical.questions),
                            canonical.answer,
                        )
                        updated += int(did_update)
                        await repository.delete_dialogue_qa(
                            list(decision.existing_ids[1:])
                        )
                    else:
                        await repository.add_dialogue_qa(
                            canonical.category,
                            "\n".join(canonical.questions),
                            canonical.answer,
                        )
                        created += 1

                    kept_id = decision.staging_ids[0]
                    discarded_ids = list(decision.staging_ids[1:])
                    await repository.set_staging_outcomes(kept_id, discarded_ids)
                    kept += 1
                    discarded += len(discarded_ids)

        for decision in decisions:
            if decision.rejection_reason is not None:
                reason = decision.rejection_reason
            elif not decision.existing_ids:
                reason = "created_canonical"
            elif len(decision.existing_ids) > 1:
                reason = "merged_existing_and_retired_duplicates"
            else:
                reason = "merged_existing"
            logger.info(
                "knowledge_dedupe_decision",
                extra={
                    "staging_ids": list(decision.staging_ids),
                    "existing_chunk_ids": list(decision.existing_ids),
                    "reason": reason,
                },
            )

        return DedupeStats(
            staging=len(staging_rows),
            groups=len(decisions),
            created=created,
            updated=updated,
            conflicts=conflicts,
            kept=kept,
            discarded=discarded,
        )
