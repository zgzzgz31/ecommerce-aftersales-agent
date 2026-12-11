"""Manual FAQ publication: reserve a unique job before creating its chunk."""

import hashlib
import json

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import BackgroundJob, KnowledgeChunk
from app.repositories.background_job_repo import BackgroundJobRepository


class AdminKnowledgeService:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def create(self, category: str, questions: str, answer: str) -> dict:
        values = dict(category=category.strip(), questions=questions.strip(), answer=answer.strip())
        digest = hashlib.sha256(json.dumps(values, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        async with self.session.begin():
            job = await BackgroundJobRepository(self.session).enqueue(
                'vectorize_pending', {}, f'knowledge:manual:{digest}', 'admin_knowledge',
            )
            # enqueue's unique key arbitrates concurrent identical submissions.
            # Lock and refresh before reading the winner's chunk reference.
            job = await self.session.scalar(select(BackgroundJob).where(
                BackgroundJob.id == job.id,
            ).with_for_update().execution_options(populate_existing=True))
            chunk_id = (job.payload or {}).get('chunk_id')
            duplicate = chunk_id is not None
            if duplicate:
                chunk = await self.session.get(KnowledgeChunk, chunk_id)
                if chunk is None:
                    raise HTTPException(409, 'Knowledge publication reference is missing')
            else:
                chunk = KnowledgeChunk(**values, content_type='faq', vectorize_status='pending')
                self.session.add(chunk)
                await self.session.flush()
                job.payload = {'chunk_id': chunk.id}
            return {'chunk_id': chunk.id, 'vectorize_status': chunk.vectorize_status, 'job_id': job.id, 'duplicate': duplicate}
