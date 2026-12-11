"""Transactional Markdown document ingestion."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from app.knowledge.chunker import chunk_document
from app.knowledge.markdown_parser import parse_document
from app.repositories.knowledge_job_repo import KnowledgeJobRepository
from app.repositories.knowledge_repo import KnowledgeRepository


class SourceVersionConflict(RuntimeError):
    """Raised when an already ingested source has changed."""


@dataclass(frozen=True)
class IngestResult:
    status: str
    chunks: int


class DocumentIngestor:
    def __init__(
        self,
        session_factory,
        source_root: Path,
        soft_limit: int,
        overlap_target: int,
        hard_limit: int,
    ):
        self.session_factory = session_factory
        self.source_root = Path(source_root)
        self.soft_limit = soft_limit
        self.overlap_target = overlap_target
        self.hard_limit = hard_limit

    async def ingest_file(self, path: Path) -> IngestResult:
        source_path = Path(path)
        source_ref = source_path.relative_to(self.source_root).as_posix()
        source_version = hashlib.sha256(source_path.read_bytes()).hexdigest()

        async with self.session_factory() as session:
            async with session.begin():
                jobs = KnowledgeJobRepository(session)
                old = await jobs.get("ingest-docs", source_ref)
                if old and old.source_version == source_version:
                    return IngestResult(status="unchanged", chunks=0)
                if old:
                    raise SourceVersionConflict(
                        f"{source_ref} changed; automatic replacement is disabled"
                    )

                document = parse_document(source_path, self.source_root)
                candidates = chunk_document(
                    document,
                    self.soft_limit,
                    self.overlap_target,
                    self.hard_limit,
                )
                repo = KnowledgeRepository(session)
                rows = await repo.add_candidates(candidates)
                await session.flush()
                await repo.link_in_order(rows)
                await jobs.upsert(
                    "ingest-docs",
                    source_ref,
                    cursor_value=None,
                    source_version=source_version,
                )

        return IngestResult(status="inserted", chunks=len(candidates))
