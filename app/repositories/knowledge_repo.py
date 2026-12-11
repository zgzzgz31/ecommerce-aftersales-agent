"""Data access operations for persisted knowledge chunks."""

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.knowledge.schemas import (
    ChunkExcerpt,
    KnowledgeCandidate,
    KnowledgeChunkContext,
    KnowledgeFilterValues,
)
from app.models.db_models import KnowledgeChunk, QaExtractionStaging


class KnowledgeRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def add_candidates(self, candidates: list[KnowledgeCandidate]) -> list[KnowledgeChunk]:
        rows = [KnowledgeChunk(**candidate.model_dump()) for candidate in candidates]
        self.session.add_all(rows)
        return rows

    async def add_review_publication(
        self, category: str, question: str, answer: str
    ) -> KnowledgeChunk:
        row = KnowledgeChunk(
            category=category,
            questions=question,
            answer=answer,
            content_type="review_qa",
            vector_id=None,
            vectorize_status="pending",
        )
        self.session.add(row)
        await self.session.flush()
        return row

    async def link_in_order(self, rows: list[KnowledgeChunk]) -> None:
        for index, row in enumerate(rows):
            row.prev_chunk_id = rows[index - 1].id if index else None
            row.next_chunk_id = rows[index + 1].id if index + 1 < len(rows) else None

    async def list_pending(self, after_id: int, limit: int) -> list[KnowledgeChunk]:
        result = await self.session.execute(
            select(KnowledgeChunk)
            .where(
                KnowledgeChunk.id > after_id,
                KnowledgeChunk.vectorize_status == "pending",
            )
            .order_by(KnowledgeChunk.id)
            .limit(limit)
        )
        return list(result.scalars())

    async def reset_done_for_reindex(self) -> int:
        result = await self.session.execute(
            update(KnowledgeChunk)
            .where(KnowledgeChunk.vectorize_status == "done")
            .values(vector_id=None, vectorize_status="pending")
        )
        return int(result.rowcount or 0)

    async def mark_vectorized(self, snapshots: list[KnowledgeChunk]) -> list[int]:
        if not snapshots:
            return []
        result = await self.session.execute(
            select(KnowledgeChunk)
            .where(KnowledgeChunk.id.in_([row.id for row in snapshots]))
            .order_by(KnowledgeChunk.id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        current_rows = {row.id: row for row in result.scalars()}
        completed = []
        for snapshot in snapshots:
            current = current_rows.get(snapshot.id)
            if current is None:
                continue
            # Compare exact values in Python while holding the row lock; MySQL
            # text collation may consider distinct canonical inputs equal.
            unchanged = (
                current.category,
                current.questions,
                current.answer,
                current.content_type,
                current.is_key_clause,
                current.section_path,
            ) == (
                snapshot.category,
                snapshot.questions,
                snapshot.answer,
                snapshot.content_type,
                snapshot.is_key_clause,
                snapshot.section_path,
            )
            if not unchanged:
                current.vector_id = None
                current.vectorize_status = "pending"
            elif current.vectorize_status == snapshot.vectorize_status == "pending":
                current.vector_id = str(current.id)
                current.vectorize_status = "done"
                completed.append(current.id)
        return completed

    async def get_done_by_ids(self, ids: list[int]) -> dict[int, KnowledgeChunk]:
        if not ids:
            return {}
        result = await self.session.execute(
            select(KnowledgeChunk).where(
                KnowledgeChunk.id.in_(ids),
                KnowledgeChunk.vectorize_status == "done",
            )
        )
        return {row.id: row for row in result.scalars()}

    async def list_dialogue_qa(self) -> list[KnowledgeChunk]:
        result = await self.session.execute(
            select(KnowledgeChunk)
            .where(KnowledgeChunk.content_type == "dialogue_qa")
            .order_by(KnowledgeChunk.id)
        )
        return list(result.scalars())

    async def list_extracted_staging(
        self, batch_no: str | None = None
    ) -> list[QaExtractionStaging]:
        statement = select(QaExtractionStaging).where(
            QaExtractionStaging.status == "extracted"
        )
        if batch_no is not None:
            statement = statement.where(QaExtractionStaging.batch_no == batch_no)
        result = await self.session.execute(statement.order_by(QaExtractionStaging.id))
        return list(result.scalars())

    async def add_dialogue_qa(
        self, category: str, questions: str, answer: str
    ) -> KnowledgeChunk:
        row = KnowledgeChunk(
            category=category,
            questions=questions,
            answer=answer,
            content_type="dialogue_qa",
            vector_id=None,
            vectorize_status="pending",
        )
        self.session.add(row)
        return row

    async def update_dialogue_qa(
        self, chunk_id: int, category: str, questions: str, answer: str
    ) -> bool:
        result = await self.session.execute(
            select(KnowledgeChunk)
            .where(
                KnowledgeChunk.id == chunk_id,
                KnowledgeChunk.content_type == "dialogue_qa",
            )
            .with_for_update()
        )
        row = result.scalar_one()
        changed = (row.category, row.questions, row.answer) != (
            category,
            questions,
            answer,
        )
        if changed:
            row.category = category
            row.questions = questions
            row.answer = answer
            row.vector_id = None
            row.vectorize_status = "pending"
        return changed

    async def delete_dialogue_qa(self, chunk_ids: list[int]) -> None:
        if not chunk_ids:
            return
        await self.session.execute(
            delete(KnowledgeChunk).where(
                KnowledgeChunk.id.in_(chunk_ids),
                KnowledgeChunk.content_type == "dialogue_qa",
            )
        )

    async def set_staging_outcomes(
        self, kept_id: int | None, discarded_ids: list[int]
    ) -> None:
        if kept_id is not None:
            await self.session.execute(
                update(QaExtractionStaging)
                .where(
                    QaExtractionStaging.id == kept_id,
                    QaExtractionStaging.status == "extracted",
                )
                .values(status="kept")
            )
        if discarded_ids:
            await self.session.execute(
                update(QaExtractionStaging)
                .where(
                    QaExtractionStaging.id.in_(discarded_ids),
                    QaExtractionStaging.status == "extracted",
                )
                .values(status="discarded")
            )

    async def list_filter_values(self) -> KnowledgeFilterValues:
        categories = await self.session.scalars(
            select(KnowledgeChunk.category)
            .where(KnowledgeChunk.category.is_not(None))
            .distinct()
        )
        content_types = await self.session.scalars(
            select(KnowledgeChunk.content_type)
            .where(KnowledgeChunk.content_type.is_not(None))
            .distinct()
        )
        return KnowledgeFilterValues(
            categories=frozenset(categories),
            content_types=frozenset(content_types),
        )

    async def get_context(self, chunk_id: int) -> KnowledgeChunkContext | None:
        current = await self.session.get(KnowledgeChunk, chunk_id)
        if current is None:
            return None

        previous = (
            await self.session.get(KnowledgeChunk, current.prev_chunk_id)
            if current.prev_chunk_id is not None
            else None
        )
        next_row = (
            await self.session.get(KnowledgeChunk, current.next_chunk_id)
            if current.next_chunk_id is not None
            else None
        )
        return KnowledgeChunkContext(
            current=self._to_excerpt(current),
            previous=self._to_excerpt(previous) if previous is not None else None,
            next=self._to_excerpt(next_row) if next_row is not None else None,
        )

    @staticmethod
    def _to_excerpt(row: KnowledgeChunk) -> ChunkExcerpt:
        return ChunkExcerpt(
            id=row.id,
            section_path=row.section_path,
            content_type=row.content_type,
            question=row.questions,
            answer=row.answer,
        )
