"""Independently schedulable offline knowledge-building jobs."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from pathlib import Path
import sys
import time
from typing import Callable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.database import AsyncSessionLocal
from app.knowledge.deduplication import DialogueCanonicalMerger, DialogueDeduplicator
from app.knowledge.dialogue_extraction import DialogueKnowledgeExtractor
from app.knowledge.dialogue_mining import DialogueMiner
from app.knowledge.document_ingestion import DocumentIngestor
from app.knowledge.runtime_client import KnowledgeRuntimeClient
from app.knowledge.vectorization import PendingVectorizer
from app.repositories.knowledge_repo import KnowledgeRepository


logger = logging.getLogger(__name__)


class AuditFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        audit = {"event": record.getMessage()}
        for field in (
            "batch_no", "chunk_ids", "done_ids", "retry_ids", "staging_ids",
            "existing_chunk_ids", "reason", "error_class", "failure_stage", "job_name",
        ):
            if hasattr(record, field):
                audit[field] = getattr(record, field)
        return json.dumps(audit, ensure_ascii=False)


@dataclass(frozen=True)
class JobCounts:
    """Operational accounting returned by a completed build stage."""

    input_count: int
    success_count: int
    discard_count: int
    pending_count: int
    done_count: int


class BuildStageError(RuntimeError):
    """Preserve the stage that failed while executing the composite build."""

    def __init__(self, stage: str) -> None:
        super().__init__(f"knowledge build stage failed: {stage}")
        self.stage = stage


def log_job_record(
    *,
    job_name: str,
    batch_no: str,
    source_ref: str | None,
    input_count: int,
    success_count: int,
    discard_count: int,
    pending_count: int,
    done_count: int,
    duration_ms: int,
    failure_stage: str | None = None,
) -> None:
    """Emit operational counts only; source text and dialogue content never enter logs."""
    record = {
        "job_name": job_name,
        "batch_no": batch_no,
        "source_ref": source_ref,
        "input_count": input_count,
        "success_count": success_count,
        "discard_count": discard_count,
        "pending_count": pending_count,
        "done_count": done_count,
        "duration_ms": duration_ms,
        "failure_stage": failure_stage,
    }
    serialized = json.dumps(record, ensure_ascii=False)
    logger.info("%s", serialized)
    print(serialized)


def _source_root() -> Path:
    source_root = Path(settings.knowledge_source_dir)
    return source_root if source_root.is_absolute() else PROJECT_ROOT / source_root


async def run_ingest() -> JobCounts:
    """Ingest source Markdown in deterministic path order."""
    started = time.perf_counter()
    source_root = _source_root()
    ingestor = DocumentIngestor(
        AsyncSessionLocal,
        source_root,
        settings.knowledge_chunk_soft_limit,
        settings.knowledge_overlap_target,
        settings.knowledge_chunk_soft_limit * 2,
    )
    inserted = unchanged = pending = 0
    for source in sorted(source_root.rglob("*.md")):
        if source.name.lower() == "readme.md":
            continue
        result = await ingestor.ingest_file(source)
        inserted += int(result.status == "inserted")
        unchanged += int(result.status == "unchanged")
        pending += result.chunks
        log_job_record(
            job_name="ingest-docs",
            batch_no="docs",
            source_ref=source.relative_to(source_root).as_posix(),
            input_count=1,
            success_count=int(result.status == "inserted"),
            discard_count=int(result.status == "unchanged"),
            pending_count=result.chunks,
            done_count=0,
            duration_ms=int((time.perf_counter() - started) * 1000),
        )
    log_job_record(
        job_name="ingest-docs",
        batch_no="docs",
        source_ref=None,
        input_count=inserted + unchanged,
        success_count=inserted,
        discard_count=unchanged,
        pending_count=pending,
        done_count=0,
        duration_ms=int((time.perf_counter() - started) * 1000),
    )
    return JobCounts(
        input_count=inserted + unchanged,
        success_count=inserted,
        discard_count=unchanged,
        pending_count=pending,
        done_count=0,
    )


async def run_mine() -> JobCounts:
    """Extract inactive dialogues and globally deduplicate the staged results."""
    started = time.perf_counter()
    now = datetime.now(timezone.utc)
    batch_no = now.strftime("%Y%m%dT%H%M%SZ")
    miner = DialogueMiner(AsyncSessionLocal, DialogueKnowledgeExtractor())
    mining = await miner.mine(
        now - timedelta(minutes=settings.knowledge_dialogue_idle_minutes), batch_no
    )
    async with KnowledgeRuntimeClient(
        settings.knowledge_runtime_url,
        settings.knowledge_runtime_timeout_seconds,
    ) as runtime:
        dedupe = await DialogueDeduplicator(
            AsyncSessionLocal,
            runtime,
            DialogueCanonicalMerger(),
        ).run()
    log_job_record(
        job_name="mine-dialogues",
        batch_no=batch_no,
        source_ref=None,
        input_count=mining.turns,
        success_count=dedupe.kept,
        discard_count=dedupe.discarded,
        pending_count=dedupe.created + dedupe.updated,
        done_count=0,
        duration_ms=int((time.perf_counter() - started) * 1000),
    )
    return JobCounts(
        input_count=mining.turns,
        success_count=dedupe.kept,
        discard_count=dedupe.discarded,
        pending_count=dedupe.created + dedupe.updated,
        done_count=0,
    )


async def run_vectorize() -> JobCounts:
    """Vectorize pending authoritative rows through the external runtime only."""
    started = time.perf_counter()
    stats = await _run_pending_vectorizer(_acceptance_failure_hook())
    log_job_record(
        job_name="vectorize-pending",
        batch_no="pending",
        source_ref=None,
        input_count=stats.done,
        success_count=stats.done,
        discard_count=0,
        pending_count=0,
        done_count=stats.done,
        duration_ms=int((time.perf_counter() - started) * 1000),
    )
    return JobCounts(
        input_count=stats.done,
        success_count=stats.done,
        discard_count=0,
        pending_count=0,
        done_count=stats.done,
    )


def _acceptance_failure_hook() -> Callable[[list[int]], None] | None:
    if os.getenv("KNOWLEDGE_FAIL_AFTER_UPSERT") != "1":
        return None

    def fail_after_upsert(_ids: list[int]) -> None:
        raise RuntimeError("acceptance_failure_after_upsert")

    return fail_after_upsert


async def _run_pending_vectorizer(
    after_upsert_hook: Callable[[list[int]], None] | None = None,
):
    async with KnowledgeRuntimeClient(
        settings.knowledge_runtime_url,
        settings.knowledge_runtime_timeout_seconds,
    ) as runtime:
        return await PendingVectorizer(
            AsyncSessionLocal, runtime, settings.knowledge_vectorize_batch_size
        ).run(after_upsert_hook=after_upsert_hook)


async def run_reindex(
    after_upsert_hook: Callable[[list[int]], None] | None = None,
) -> JobCounts:
    """Rebuild all vectors after committing the authoritative reset."""
    started = time.perf_counter()
    async with AsyncSessionLocal.begin() as session:
        await KnowledgeRepository(session).reset_done_for_reindex()

    async with KnowledgeRuntimeClient(
        settings.knowledge_runtime_url,
        settings.knowledge_runtime_timeout_seconds,
    ) as runtime:
        await runtime.reset()

    effective_hook = after_upsert_hook or _acceptance_failure_hook()
    stats = await _run_pending_vectorizer(effective_hook)
    log_job_record(
        job_name="reindex-knowledge",
        batch_no="reindex",
        source_ref=None,
        input_count=stats.done,
        success_count=stats.done,
        discard_count=0,
        pending_count=0,
        done_count=stats.done,
        duration_ms=int((time.perf_counter() - started) * 1000),
    )
    return JobCounts(
        input_count=stats.done,
        success_count=stats.done,
        discard_count=0,
        pending_count=0,
        done_count=stats.done,
    )


async def run_build() -> int:
    """Run the complete offline build in its required stage order."""
    started = time.perf_counter()
    stage_results: list[JobCounts] = []
    for stage_name, stage in (
        ("ingest-docs", run_ingest),
        ("mine-dialogues", run_mine),
        ("vectorize-pending", run_vectorize),
    ):
        try:
            stage_results.append(await stage())
        except Exception as error:
            raise BuildStageError(stage_name) from error

    counts = JobCounts(
        input_count=sum(result.input_count for result in stage_results),
        success_count=sum(result.success_count for result in stage_results),
        discard_count=sum(result.discard_count for result in stage_results),
        pending_count=sum(result.pending_count for result in stage_results),
        done_count=sum(result.done_count for result in stage_results),
    )
    log_job_record(
        job_name="build-knowledge",
        batch_no="build",
        source_ref=None,
        input_count=counts.input_count,
        success_count=counts.success_count,
        discard_count=counts.discard_count,
        pending_count=counts.pending_count,
        done_count=counts.done_count,
        duration_ms=int((time.perf_counter() - started) * 1000),
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="knowledge-cli")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest-docs")
    sub.add_parser("mine-dialogues")
    sub.add_parser("vectorize-pending")
    sub.add_parser("reindex-knowledge")
    sub.add_parser("build-knowledge")
    return parser


async def dispatch(command: str) -> int:
    actions = {
        "ingest-docs": run_ingest,
        "mine-dialogues": run_mine,
        "vectorize-pending": run_vectorize,
        "reindex-knowledge": run_reindex,
        "build-knowledge": run_build,
    }
    try:
        await actions[command]()
        return 0
    except Exception as error:
        log_job_record(
            job_name=command,
            batch_no="failed",
            source_ref=None,
            input_count=0,
            success_count=0,
            discard_count=0,
            pending_count=0,
            done_count=0,
            duration_ms=0,
            failure_stage=error.stage if isinstance(error, BuildStageError) else command,
        )
        logger.error(
            "knowledge_job_failed error_class=%s stage=%s",
            type(error).__name__,
            error.stage if isinstance(error, BuildStageError) else command,
            extra={"job_name": command},
        )
        return 1


if __name__ == "__main__":
    handler = logging.StreamHandler()
    handler.setFormatter(AuditFormatter())
    logging.basicConfig(level=logging.INFO, handlers=[handler])
    args = build_parser().parse_args()
    raise SystemExit(asyncio.run(dispatch(args.command)))
