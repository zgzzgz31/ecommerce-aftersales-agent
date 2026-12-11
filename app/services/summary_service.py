"""Non-blocking, append-only conversation summarization."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Iterable, Sequence
from typing import Any, Callable

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI

from app.config import settings
from app.database import AsyncSessionLocal
from app.prompts.conversation_summary_prompt import build_conversation_summary_prompt
from app.repositories.conversation_repo import ConversationRepository
from app.repositories.conversation_summary_repo import ConversationSummaryRepository
from app.services.context_types import ContextMessage
from app.services.token_budget import TokenEstimator


logger = logging.getLogger(__name__)


def _response_text(response: Any) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif hasattr(item, "text"):
                parts.append(str(item.text))
        return "".join(parts).strip()
    return str(content or "").strip()


class SummaryService:
    """Schedule at most one summary task per conversation.

    ``schedule`` is intentionally synchronous and only creates an asyncio
    task.  The request that is streaming the answer therefore never waits for
    the model or database work used by the summary.
    """

    def __init__(
        self,
        model: Any | None = None,
        *,
        session_factory: Callable[[], Any] = AsyncSessionLocal,
        estimator: Any | None = None,
        layer2_budget: int | None = None,
        trigger_ratio: float | None = None,
    ) -> None:
        self.model = model or ChatOpenAI(
            model=settings.model_name,
            temperature=0,
            max_tokens=min(512, settings.max_output_tokens),
            streaming=False,
            base_url=settings.openai_api_base,
            api_key=settings.openai_api_key,
        )
        self.session_factory = session_factory
        self.estimator = estimator or TokenEstimator(
            ascii_chars_per_token=settings.tokenizer_ascii_chars_per_token,
            cjk_chars_per_token=settings.tokenizer_cjk_chars_per_token,
            json_chars_per_token=settings.tokenizer_json_chars_per_token,
        )
        self.layer2_budget = layer2_budget if layer2_budget is not None else max(
            1, int(settings.model_context_window * settings.summary_layer1_ratio * 0.3)
        )
        self.trigger_ratio = (
            settings.summary_trigger_ratio if trigger_ratio is None else trigger_ratio
        )
        self._tasks: dict[int, asyncio.Task[Any]] = {}
        self._locks: dict[int, asyncio.Lock] = {}

    def _lock_for(self, conversation_id: int) -> asyncio.Lock:
        lock = self._locks.get(conversation_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[conversation_id] = lock
        return lock

    async def cancel_conversation(self, conversation_id: int) -> None:
        """Finish cancellation before deleting this conversation's saved rows."""
        task = self._tasks.get(conversation_id)
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        self._tasks.pop(conversation_id, None)
        self._locks.pop(conversation_id, None)

    @staticmethod
    def _message_tokens(estimator: Any, messages: Sequence[ContextMessage]) -> int:
        rendered = [
            HumanMessage(content=f"[{item.role}] {item.content}")
            for item in messages
            if str(item.content or "").strip()
        ]
        estimate_messages = getattr(estimator, "estimate_messages", None)
        if callable(estimate_messages):
            return int(estimate_messages(rendered))
        estimate_text = getattr(estimator, "estimate_text", None)
        if callable(estimate_text):
            return sum(int(estimate_text(str(message.content))) for message in rendered)
        return sum(max(1, len(str(message.content)) // 4) for message in rendered)

    async def summarize_batch(
        self,
        messages: Sequence[ContextMessage],
        existing_summaries: Iterable[Any] = (),
    ) -> str:
        """Summarize one uncaptured range and reject empty model responses."""

        prompt = build_conversation_summary_prompt(messages, existing_summaries)
        response = await self.model.ainvoke([HumanMessage(content=prompt)])
        summary = _response_text(response)
        if not summary:
            raise ValueError("summary model returned empty content")
        return summary

    def schedule(
        self,
        conversation_id: int,
        *,
        messages: Sequence[ContextMessage],
        from_msg_id: int,
        upto_msg_id: int,
    ) -> bool:
        """Schedule a summary when the layer-2 threshold has been crossed."""

        if from_msg_id < 1 or upto_msg_id < from_msg_id:
            self._log("summary_skip", conversation_id, from_msg_id, upto_msg_id, reason="invalid_bounds")
            return False
        task = self._tasks.get(conversation_id)
        if task is not None and not task.done():
            self._log("summary_skip", conversation_id, from_msg_id, upto_msg_id, reason="already_running")
            return False
        candidates = [item for item in messages if item.id is not None]
        tokens = self._message_tokens(self.estimator, candidates)
        trigger_tokens = max(1, int(self.layer2_budget * self.trigger_ratio))
        if tokens < trigger_tokens:
            self._log(
                "summary_skip",
                conversation_id,
                from_msg_id,
                upto_msg_id,
                trigger_tokens=tokens,
                budget=trigger_tokens,
                reason="below_threshold",
            )
            return False
        self._log(
            "summary_trigger",
            conversation_id,
            from_msg_id,
            upto_msg_id,
            trigger_tokens=tokens,
            budget=trigger_tokens,
        )
        task = asyncio.create_task(
            self._run(
                conversation_id,
                messages=tuple(candidates),
                from_msg_id=from_msg_id,
                upto_msg_id=upto_msg_id,
            ),
            name=f"conversation-summary-{conversation_id}",
        )
        self._tasks[conversation_id] = task
        task.add_done_callback(lambda _: self._tasks.pop(conversation_id, None))
        return True

    async def _run(
        self,
        conversation_id: int,
        *,
        messages: Sequence[ContextMessage],
        from_msg_id: int,
        upto_msg_id: int,
    ) -> None:
        started = time.monotonic()
        self._log("summary_start", conversation_id, from_msg_id, upto_msg_id)
        async with self._lock_for(conversation_id):
            try:
                async with self.session_factory() as session:
                    conversation_repo = ConversationRepository(session)
                    conversation = await conversation_repo.get_by_id(conversation_id)
                    if conversation is None:
                        raise ValueError("conversation not found")
                    already_upto = getattr(conversation, "summary_upto_msg_id", None)
                    if already_upto is not None and already_upto >= upto_msg_id:
                        self._log(
                            "summary_skip", conversation_id, from_msg_id, upto_msg_id,
                            reason="already_captured",
                        )
                        return
                    summary_repo = ConversationSummaryRepository(session)
                    existing = await summary_repo.list_for_conversation(conversation_id)
                # Do not hold a database transaction/connection during model
                # latency.  Persistence below gets its own short transaction.
                summary = await self.summarize_batch(messages, existing)
                async with self.session_factory() as session:
                    conversation_repo = ConversationRepository(session)
                    conversation = await conversation_repo.get_by_id(conversation_id)
                    if conversation is None:
                        raise ValueError("conversation not found")
                    summary_repo = ConversationSummaryRepository(session)
                    row = await summary_repo.append(
                        conversation_id,
                        from_msg_id,
                        upto_msg_id,
                        summary,
                    )
                    segments = await summary_repo.list_for_conversation(conversation_id)
                    projection = "\n".join(
                        str(item.content).strip() for item in segments if str(item.content).strip()
                    )
                    # Keep the current layer-1 anchor when one already exists.
                    # The summarized interval is the layer-2 range immediately
                    # before that anchor; only the summary anchor advances.
                    current_layer1 = getattr(conversation, "layer1_from_msg_id", None)
                    await conversation_repo.update_context_boundaries(
                        conversation_id,
                        summary=projection,
                        summary_upto_msg_id=max(
                            int(getattr(item, "upto_msg_id")) for item in segments
                        ),
                        layer1_from_msg_id=current_layer1 or upto_msg_id,
                    )
                    await session.commit()
                    self._log(
                        "summary_done", conversation_id, from_msg_id, upto_msg_id,
                        duration_ms=round((time.monotonic() - started) * 1000, 2),
                        segment_id=getattr(row, "id", None),
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._log(
                    "summary_failed", conversation_id, from_msg_id, upto_msg_id,
                    duration_ms=round((time.monotonic() - started) * 1000, 2),
                    reason=str(exc),
                )
                self._log(
                    "summary_fail", conversation_id, from_msg_id, upto_msg_id,
                    duration_ms=round((time.monotonic() - started) * 1000, 2),
                    reason=str(exc),
                )

    async def wait_for_tasks(self) -> None:
        """Wait for currently scheduled tasks, primarily for tests/shutdown."""

        tasks = [task for task in self._tasks.values() if not task.done()]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    @staticmethod
    def _log(event: str, conversation_id: int, from_msg_id: int, upto_msg_id: int, **fields: Any) -> None:
        details = " ".join(f"{key}={value!r}" for key, value in fields.items())
        logger.info(
            "%s conversation_id=%s from_msg_id=%s upto_msg_id=%s %s",
            event,
            conversation_id,
            from_msg_id,
            upto_msg_id,
            details,
        )


__all__ = ["SummaryService"]
