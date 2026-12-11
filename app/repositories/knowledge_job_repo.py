"""Data access operations for knowledge job checkpoints."""

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import KnowledgeJobCheckpoint


class KnowledgeJobRepository:
    def __init__(self, session: AsyncSession):
        self.session = session

    async def get(self, task_name: str, source_ref: str) -> KnowledgeJobCheckpoint | None:
        return await self.session.get(KnowledgeJobCheckpoint, (task_name, source_ref))

    async def upsert(
        self,
        task_name: str,
        source_ref: str,
        *,
        cursor_value: int | None,
        source_version: str | None,
    ) -> None:
        checkpoint = await self.get(task_name, source_ref)
        if checkpoint is None:
            self.session.add(
                KnowledgeJobCheckpoint(
                    task_name=task_name,
                    source_ref=source_ref,
                    cursor_value=cursor_value,
                    source_version=source_version,
                )
            )
            return

        checkpoint.cursor_value = cursor_value
        checkpoint.source_version = source_version
