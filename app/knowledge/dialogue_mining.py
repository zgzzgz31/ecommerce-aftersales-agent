"""Incremental orchestration for mining reusable knowledge from dialogues."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime

from app.config import settings
from app.knowledge.privacy import contains_pii
from app.knowledge.schemas import DialogueTranscript, ExtractedQa
from app.repositories.dialogue_mining_repo import DialogueMiningRepository
from app.repositories.knowledge_job_repo import KnowledgeJobRepository


@dataclass(frozen=True)
class MiningStats:
    conversations: int
    turns: int
    staged: int


class DialogueMiner:
    def __init__(self, session_factory, extractor, batch_size: int | None = None):
        self.session_factory = session_factory
        self.extractor = extractor
        self.batch_size = batch_size or settings.knowledge_extraction_batch_size

    async def mine(self, cutoff: datetime, batch_no: str) -> MiningStats:
        transcripts = await self._load_transcripts(cutoff)
        if not transcripts:
            return MiningStats(conversations=0, turns=0, staged=0)

        extracted = await self.extractor.extract(transcripts)
        allowed_refs = {transcript.source_ref for transcript in transcripts}
        accepted = [
            item
            for item in extracted
            if item.source_ref in allowed_refs and not contains_pii(item.model_dump_json())
        ]
        items_by_source: dict[str, list[ExtractedQa]] = defaultdict(list)
        for item in accepted:
            items_by_source[item.source_ref].append(item)

        for transcript in transcripts:
            async with self.session_factory() as session:
                async with session.begin():
                    repository = DialogueMiningRepository(session)
                    await repository.add_staging(
                        batch_no, items_by_source[transcript.source_ref]
                    )
                    await KnowledgeJobRepository(session).upsert(
                        "mine-dialogues",
                        transcript.source_ref,
                        cursor_value=transcript.last_assistant_id,
                        source_version=None,
                    )

        return MiningStats(
            conversations=len(transcripts),
            turns=sum(len(transcript.turns) for transcript in transcripts),
            staged=len(accepted),
        )

    async def _load_transcripts(self, cutoff: datetime) -> list[DialogueTranscript]:
        transcripts: list[DialogueTranscript] = []
        async with self.session_factory() as session:
            repository = DialogueMiningRepository(session)
            jobs = KnowledgeJobRepository(session)
            conversation_ids = await repository.list_inactive_conversation_ids(
                cutoff, self.batch_size
            )
            for conversation_id in conversation_ids:
                source_ref = str(conversation_id)
                checkpoint = await jobs.get("mine-dialogues", source_ref)
                turns = await repository.load_complete_turns(
                    conversation_id,
                    checkpoint.cursor_value if checkpoint else None,
                )
                if not turns:
                    continue
                transcripts.append(
                    DialogueTranscript(
                        source_ref=source_ref,
                        turns=turns,
                        last_assistant_id=max(
                            turn.assistant_message_id for turn in turns
                        ),
                    )
                )
        return transcripts
