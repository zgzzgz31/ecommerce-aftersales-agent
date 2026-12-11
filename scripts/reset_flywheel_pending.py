"""Preview, back up, then clear pending flywheel data only. Stop worker first.

python -m scripts.reset_flywheel_pending [--apply]
Never deletes knowledge, conversations, approved/rejected reviews, or evaluation jobs.
"""
import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from sqlalchemy import delete, or_, select, func

from app.models.db_models import KnowledgeChunk, ReviewQueue, LowConfidenceQuestion


def serialize(row):
    return {column.name: getattr(row, column.name) for column in row.__table__.columns}


async def reset_pending(factory, backup_dir: Path, *, apply=False):
    async with factory.begin() as db:
        reviews = list((await db.scalars(select(ReviewQueue).where(
            ReviewQueue.review_status == '待审', ReviewQueue.published_chunk_id.is_(None),
        ).order_by(ReviewQueue.id).with_for_update())).all())
        review_ids = [row.id for row in reviews]
        sources = list((await db.scalars(select(LowConfidenceQuestion).where(or_(
            LowConfidenceQuestion.matched_review_id.in_(review_ids),
            LowConfidenceQuestion.matched_review_id.is_(None),
        )).order_by(LowConfidenceQuestion.id).with_for_update())).all())
        source_ids = [row.id for row in sources]
        result = {'applied': False, 'pending_reviews': len(reviews), 'pool_rows': len(sources)}
        if not apply:
            return result
        knowledge_count = await db.scalar(select(func.count(KnowledgeChunk.id)))
        snapshot = {'created_at': datetime.now(timezone.utc).isoformat(),
                    'scope': 'pending reviews and their sources plus unmatched sources',
                    'knowledge_count_preserved': knowledge_count,
                    'review_queue': [serialize(row) for row in reviews],
                    'low_confidence_questions': [serialize(row) for row in sources]}
        content = json.dumps(snapshot, ensure_ascii=False, indent=2, default=lambda value: value.isoformat())
        backup_dir.mkdir(parents=True, exist_ok=True)
        path = backup_dir.resolve()/f'pending-{datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")}.json'
        with path.open('x', encoding='utf-8') as file:
            file.write(content)
        # Verify the durable backup and exact primary-key set before deletion.
        saved = json.loads(path.read_text(encoding='utf-8'))
        assert [row['id'] for row in saved['review_queue']] == review_ids
        assert [row['id'] for row in saved['low_confidence_questions']] == source_ids
        if source_ids:
            await db.execute(delete(LowConfidenceQuestion).where(LowConfidenceQuestion.id.in_(source_ids)))
        if review_ids:
            await db.execute(delete(ReviewQueue).where(ReviewQueue.id.in_(review_ids), ReviewQueue.review_status == '待审'))
        assert await db.scalar(select(func.count(KnowledgeChunk.id))) == knowledge_count
        return {**result, 'applied': True, 'backup_path': str(path), 'backup_sha256': hashlib.sha256(content.encode()).hexdigest(),
                'knowledge_count_preserved': knowledge_count}


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    parser.add_argument('--backup-dir', type=Path, default=Path('backups/ch09'))
    args = parser.parse_args()
    from app.database import AsyncSessionLocal, engine
    try:
        print(json.dumps(await reset_pending(AsyncSessionLocal, args.backup_dir, apply=args.apply), ensure_ascii=True))
    finally:
        await engine.dispose()


if __name__ == '__main__':
    asyncio.run(main())
