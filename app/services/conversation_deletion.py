"""Delete one owned conversation, reconcile shared gaps, preserve published knowledge."""
from fastapi import HTTPException
from sqlalchemy import delete, select, func, or_

from app.models.db_models import (Conversation, Message, ConversationSummary, Ticket,
    ToolAuditLog, LowConfidenceQuestion, ReviewQueue, QaExtractionStaging,
    KnowledgeJobCheckpoint, BackgroundJob, ReturnApplication, TopicClassification)
from app.services.conversation_lifecycle import conversation_operation


async def delete_owned_conversation(db, conversation_id: int, visitor_id: str, clear_state):
    visitor_id = visitor_id.strip()
    if not visitor_id:
        raise HTTPException(422, 'visitor_id must not be blank')
    # Authenticate before touching checkpoints, summary tasks or related rows.
    row = await db.get(Conversation, conversation_id)
    if row is None:
        raise HTTPException(404, 'Conversation not found')
    if row.user_id != visitor_id:
        raise HTTPException(403, 'conversation belongs to another visitor')
    session_id = row.session_id
    async with conversation_operation(session_id, deletion=True):
        await db.refresh(row, with_for_update=True)
        sources = list(await db.scalars(select(LowConfidenceQuestion).where(
            LowConfidenceQuestion.conversation_id == conversation_id)
            .order_by(LowConfidenceQuestion.id).with_for_update()))
        review_ids = sorted({s.matched_review_id for s in sources if s.matched_review_id is not None})
        reviews = list(await db.scalars(select(ReviewQueue).where(
            ReviewQueue.id.in_(review_ids)).order_by(ReviewQueue.id).with_for_update())) if review_ids else []
        deleted = {}
        source_ids = [source.id for source in sources]
        if source_ids:
            result = await db.execute(delete(TopicClassification).where(
                TopicClassification.question_id.in_(source_ids)))
            deleted[TopicClassification.__tablename__] = result.rowcount
        else:
            deleted[TopicClassification.__tablename__] = 0
        for model in (LowConfidenceQuestion, ToolAuditLog, Ticket, ReturnApplication, ConversationSummary, Message):
            result = await db.execute(delete(model).where(model.conversation_id == conversation_id))
            deleted[model.__tablename__] = result.rowcount
        # Dialogue-mining uses the exact numeric conversation id as source_ref.
        result = await db.execute(delete(QaExtractionStaging).where(QaExtractionStaging.source_ref == str(conversation_id)))
        deleted['qa_extraction_staging'] = result.rowcount
        await db.execute(delete(KnowledgeJobCheckpoint).where(
            KnowledgeJobCheckpoint.task_name == 'mine-dialogues',
            KnowledgeJobCheckpoint.source_ref == str(conversation_id)))
        if sources:
            await db.execute(delete(BackgroundJob).where(
                BackgroundJob.job_type == 'review_low_confidence',
                or_(*(BackgroundJob.idempotency_key.like(f'review:source:{source.id}:attempt:%') for source in sources))))
        removed_reviews = []
        for review in reviews:
            remaining = await db.scalar(select(func.count()).select_from(LowConfidenceQuestion).where(
                LowConfidenceQuestion.matched_review_id == review.id))
            if remaining == 0 and review.review_status != '通过' and review.published_chunk_id is None:
                removed_reviews.append(review.id)
                await db.delete(review)
            else:
                review.occurrence_count = remaining
        await db.flush()
        # The two stores cannot share a transaction. Clear the checkpoint before
        # committing MySQL, and report failure/roll back if checkpoint cleanup
        # fails; retry is safe because adelete_thread is idempotent.
        try:
            await clear_state(conversation_id, session_id)
        except Exception as error:
            await db.rollback()
            raise HTTPException(503, 'Conversation state cleanup failed; please retry') from error
        await db.execute(delete(Conversation).where(Conversation.id == conversation_id))
        await db.commit()
        return {'status': 'deleted', 'conversation_id': conversation_id,
                'session_id': session_id, 'deleted': deleted,
                'removed_review_ids': removed_reviews}
