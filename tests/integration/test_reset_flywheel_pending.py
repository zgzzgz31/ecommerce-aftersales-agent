import json

import pytest
from sqlalchemy import func, select

from tests.integration.test_review_admin_api import admin_client
from app.models.db_models import KnowledgeChunk, ReviewQueue, LowConfidenceQuestion


@pytest.mark.asyncio
async def test_reset_previews_then_backs_up_only_pending_sources_and_preserves_published(admin_client, tmp_path):
    from scripts.reset_flywheel_pending import reset_pending
    _, factory = admin_client
    async with factory.begin() as db:
        db.add_all([
            KnowledgeChunk(id=10, category='a', questions='published', answer='keep'),
            ReviewQueue(id=11, normalized_question='old pending'),
            ReviewQueue(id=12, normalized_question='approved', review_status='通过', published_chunk_id=10),
            ReviewQueue(id=13, normalized_question='rejected', review_status='驳回'),
        ])
        await db.flush()
        db.add_all([
            LowConfidenceQuestion(raw_question='old', source='self_check', matched_review_id=11),
            LowConfidenceQuestion(raw_question='unprocessed', source='self_check'),
            LowConfidenceQuestion(raw_question='published source', source='self_check', matched_review_id=12),
            LowConfidenceQuestion(raw_question='rejected source', source='self_check', matched_review_id=13),
        ])
    preview = await reset_pending(factory, tmp_path, apply=False)
    assert preview['pending_reviews'] == 1 and preview['pool_rows'] == 2
    assert not list(tmp_path.iterdir())
    result = await reset_pending(factory, tmp_path, apply=True)
    backup = json.loads(open(result['backup_path'], encoding='utf-8').read())
    assert [row['id'] for row in backup['review_queue']] == [11]
    assert len(backup['low_confidence_questions']) == 2
    async with factory() as db:
        assert await db.scalar(select(func.count(KnowledgeChunk.id))) == 1
        assert await db.get(ReviewQueue, 11) is None
        assert await db.scalar(select(func.count(ReviewQueue.id))) == 2
        assert await db.scalar(select(func.count(LowConfidenceQuestion.id))) == 2
