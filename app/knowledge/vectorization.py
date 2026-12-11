"""Recoverable pending knowledge vectorization."""

from dataclasses import dataclass
import logging
from typing import Callable, Protocol
from uuid import uuid4

from app.knowledge.text import format_embedding_text
from app.repositories.knowledge_repo import KnowledgeRepository
from knowledge_runtime.schemas import KnowledgeUpsertItem


logger = logging.getLogger(__name__)


class RuntimeUpsertClient(Protocol):
    async def upsert(self, items: list[KnowledgeUpsertItem]) -> list[int]: ...


class VectorizationError(RuntimeError):
    """Raised when the runtime does not acknowledge every requested row."""


@dataclass(frozen=True)
class VectorizeStats:
    done: int


class PendingVectorizer:
    def __init__(self, session_factory, runtime: RuntimeUpsertClient, batch_size: int):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.session_factory = session_factory
        self.runtime = runtime
        self.batch_size = batch_size

    async def run(
        self, after_upsert_hook: Callable[[list[int]], None] | None = None
    ) -> VectorizeStats:
        completed = 0
        cursor = 0
        while True:
            async with self.session_factory() as session:
                rows = await KnowledgeRepository(session).list_pending(
                    cursor, self.batch_size
                )
            if not rows:
                return VectorizeStats(done=completed)

            requested = [row.id for row in rows]
            batch_no = uuid4().hex
            logger.info(
                "knowledge_vectorize_batch",
                extra={"batch_no": batch_no, "chunk_ids": requested},
            )
            try:
                items = [
                    KnowledgeUpsertItem(
                        id=row.id,
                        text=format_embedding_text(row),
                        category=row.category,
                        content_type=row.content_type,
                        is_key_clause=row.is_key_clause,
                        section_path=row.section_path,
                    )
                    for row in rows
                ]
                acknowledged = await self.runtime.upsert(
                    items
                )
                if after_upsert_hook:
                    after_upsert_hook(acknowledged)
            except Exception as error:
                logger.info(
                    "knowledge_vectorize_retry",
                    extra={"batch_no": batch_no, "retry_ids": requested,
                           "reason": "upsert_uncommitted", "error_class": type(error).__name__},
                )
                raise

            done_ids = []
            if acknowledged == requested:
                async with self.session_factory.begin() as session:
                    done_ids = await KnowledgeRepository(session).mark_vectorized(
                        rows
                    )
                completed += len(done_ids)

            logger.info(
                "knowledge_vectorize_result",
                extra={"batch_no": batch_no, "done_ids": done_ids,
                       "retry_ids": sorted(set(requested) - set(done_ids))},
            )

            if acknowledged != requested:
                missing = sorted(set(requested) - set(acknowledged))
                if missing and not (set(acknowledged) - set(requested)):
                    raise VectorizationError(
                        f"missing acknowledgements for IDs {missing}"
                    )
                raise VectorizationError(
                    f"invalid acknowledgements: expected {requested}, got {acknowledged}"
                )
            cursor = requested[-1]
