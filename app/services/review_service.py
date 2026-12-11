"""Transactional human review decisions and knowledge publication."""

from dataclasses import dataclass

from fastapi import HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import KnowledgeChunk, ReviewQueue
from app.repositories.background_job_repo import BackgroundJobRepository
from app.repositories.knowledge_repo import KnowledgeRepository
from app.repositories.review_queue_repo import ReviewQueueRepository
from app.knowledge.publication_checks import has_unresolved_editor_notes


PENDING, APPROVED, REJECTED = ReviewQueue.__table__.c.review_status.type.enums


@dataclass(frozen=True)
class PublishResult:
    review_id: int
    status: str
    publish_status: str
    chunk_id: int


class ReviewService:
    def __init__(self, session: AsyncSession):
        self.session = session
        self.reviews = ReviewQueueRepository(session)

    async def approve(self, review_id: int, category: str, answer: str) -> PublishResult:
        category = category.strip()
        answer = answer.strip()
        if not category or not answer:
            raise HTTPException(status_code=422, detail="Approved category and answer must not be blank")

        async with self.session.begin():
            review = await self.reviews.get_review(review_id, for_update=True)
            if review is None:
                raise HTTPException(status_code=404, detail="Review not found")

            if review.review_status == APPROVED:
                if (
                    review.approved_category != category
                    or review.approved_answer != answer
                    or review.published_chunk_id is None
                ):
                    raise HTTPException(status_code=409, detail="Review has already been decided")
                chunk = await self.session.get(KnowledgeChunk, review.published_chunk_id)
                if chunk is None:
                    raise HTTPException(status_code=409, detail="Published knowledge chunk is missing")
            elif review.review_status == PENDING:
                if has_unresolved_editor_notes(answer):
                    raise HTTPException(422,'答案仍含待核实的编辑备注。请先核实业务规则、改成面向客户的最终答案，再审核发布。')
                review.approved_category = category
                review.approved_answer = answer
                review.review_status = APPROVED
                review.publish_status = "pending"
                review.publish_error = None
                chunk = await KnowledgeRepository(self.session).add_review_publication(
                    category, review.normalized_question, answer
                )
                review.published_chunk_id = chunk.id
            else:
                raise HTTPException(status_code=409, detail="Review has already been decided")

            await BackgroundJobRepository(self.session).enqueue(
                "vectorize_pending",
                {"review_id": review.id, "chunk_id": chunk.id},
                f"vectorize_review:{review.id}",
                "admin_review",
            )
            return PublishResult(
                review_id=review.id,
                status=review.review_status,
                publish_status=review.publish_status,
                chunk_id=chunk.id,
            )

    async def reject(self, review_id: int) -> ReviewQueue:
        async with self.session.begin():
            review = await self.reviews.get_review(review_id, for_update=True)
            if review is None:
                raise HTTPException(status_code=404, detail="Review not found")
            if review.review_status != PENDING:
                raise HTTPException(status_code=409, detail="Review has already been decided")
            review.review_status = REJECTED
            return review
