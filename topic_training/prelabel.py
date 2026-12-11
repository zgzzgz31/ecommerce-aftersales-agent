"""Read-only real-question export and strictly validated LLM suggestions."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path

from app.knowledge.privacy import redact_pii
from app.prompts.topic_prelabel_prompt import topic_prelabel_messages
from app.topics.taxonomy import Taxonomy, validate_labels


SCRIPT_SESSION_PREFIXES = (
    "return-submit-check-", "flywheel-faq-check-", "kb-audit-",
    "refund-fix-", "flywheel-check-", "stability-",
    "delete-acceptance-", "business-smoke-",
)


def parse_labels(result: object, taxonomy: Taxonomy) -> list[str]:
    if hasattr(result, "content"):
        result = result.content
    if not isinstance(result, str):
        raise ValueError("Prelabel response must be JSON text")
    try:
        data = json.loads(result)
    except json.JSONDecodeError as exc:
        raise ValueError("Prelabel response is invalid JSON") from exc
    if not isinstance(data, dict) or set(data) != {"labels"}:
        raise ValueError("Prelabel response must contain only labels")
    return validate_labels(data["labels"], taxonomy)


async def prelabel_records(records: list[dict], model, taxonomy: Taxonomy) -> list[dict]:
    """Send only redacted question text and a fixed taxonomy to the configured LLM."""
    version = getattr(model, "model_name", None) or getattr(model, "model", None) or "unspecified"
    results = []
    for record in records:
        text = record.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Prelabel input text must be nonempty")
        safe_text = redact_pii(text)
        original = record.get("original_labels")
        if original is not None and original != []:
            validate_labels(original, taxonomy)
        raw_hash = record.get("raw_hash") or hashlib.sha256(text.encode()).hexdigest()
        if not isinstance(raw_hash, str) or not raw_hash:
            raise ValueError("Invalid raw_hash")
        result = {"text": safe_text, "raw_hash": raw_hash,
                  "original_labels": original, "suggested_labels": None,
                  "model_version": str(version), "status": "prelabel_failed"}
        if record.get("origin") in {"known_script_test", "unknown"}:
            result["origin"] = record["origin"]
        for attempt in range(2):
            try:
                response = await asyncio.wait_for(
                    model.ainvoke(topic_prelabel_messages(safe_text, taxonomy, retry=bool(attempt))),
                    timeout=30,
                )
                result["suggested_labels"] = parse_labels(response, taxonomy)
                result["status"] = "prelabeled"
                break
            except (ValueError, TypeError, KeyError):
                continue
            except Exception:
                break
        results.append(result)
    return results


async def export_real_pool(session_factory, output: Path, *, limit: int = 500) -> dict:
    """Export a bounded read-only snapshot without session or conversation IDs."""
    from sqlalchemy import select
    from app.models.db_models import Conversation, LowConfidenceQuestion

    output = Path(output)
    if output.exists():
        raise ValueError("Pool output already exists")
    if not 1 <= limit <= 5000:
        raise ValueError("Pool export limit must be in 1..5000")
    async with session_factory() as session:
        result = await session.execute(
            select(LowConfidenceQuestion.raw_question, Conversation.session_id)
            .select_from(LowConfidenceQuestion)
            .outerjoin(Conversation, LowConfidenceQuestion.conversation_id == Conversation.id)
            .order_by(LowConfidenceQuestion.id).limit(limit + 1)
        )
        source_rows = result.all()
    truncated = len(source_rows) > limit
    rows = []
    for content, session_id in source_rows[:limit]:
        if not isinstance(content, str) or not content.strip():
            continue
        rows.append({"text": redact_pii(content),
                     "raw_hash": hashlib.sha256(content.encode()).hexdigest(),
                     "origin": "known_script_test" if session_id and session_id.startswith(SCRIPT_SESSION_PREFIXES) else "unknown",
                     "original_labels": None})
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return {"exported": len(rows), "known_script_test": sum(row["origin"] == "known_script_test" for row in rows),
            "unknown_origin": sum(row["origin"] == "unknown" for row in rows), "truncated": truncated,
            "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest()}
