"""Topic result persistence; the caller owns the session transaction."""

import json

from sqlalchemy import func, select
from sqlalchemy.dialects.mysql import insert as mysql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.db_models import LowConfidenceQuestion, TopicClassification
from app.topics.taxonomy import load_taxonomy, validate_labels


class TopicClassificationRepository:
    def __init__(self, session: AsyncSession):
        self.session = session
        self.taxonomy = load_taxonomy()

    async def pending(self, limit: int = 32) -> list[LowConfidenceQuestion]:
        if limit < 1:
            raise ValueError("limit must be positive")
        statement = (
            select(LowConfidenceQuestion)
            .outerjoin(TopicClassification, TopicClassification.question_id == LowConfidenceQuestion.id)
            .where(TopicClassification.id.is_(None))
            .order_by(LowConfidenceQuestion.created_at, LowConfidenceQuestion.id)
            .limit(limit)
        )
        return list((await self.session.scalars(statement)).all())

    async def save_batch(self, rows: list[dict], *, replace_existing: bool = False) -> int:
        if not rows:
            return 0
        validated = {}
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("Each classification must be an object")
            question_id = row.get("question_id")
            if isinstance(question_id, bool) or not isinstance(question_id, int) or question_id < 1:
                raise ValueError("question_id must be a positive integer")
            if question_id in validated:
                raise ValueError("Duplicate question_id in batch")
            validated[question_id] = validate_labels(row.get("labels"), self.taxonomy)

        # Lock parent rows in the same order as conversation deletion.
        parents = (await self.session.scalars(
            select(LowConfidenceQuestion.id)
            .where(LowConfidenceQuestion.id.in_(validated))
            .order_by(LowConfidenceQuestion.id)
            .with_for_update()
        )).all()
        if not parents:
            return 0
        existing = set((await self.session.scalars(
            select(TopicClassification.question_id).where(TopicClassification.question_id.in_(parents))
        )).all())
        dialect = self.session.bind.dialect.name
        changed = 0
        for question_id in parents:
            if question_id in existing and not replace_existing:
                continue
            values = {"question_id": question_id, "labels": validated[question_id]}
            if dialect == "mysql":
                statement = mysql_insert(TopicClassification).values(**values)
                update = (
                    {"labels": statement.inserted.labels, "classified_at": func.current_timestamp()}
                    if replace_existing else {"question_id": TopicClassification.question_id}
                )
                statement = statement.on_duplicate_key_update(**update)
            elif dialect == "sqlite":
                statement = sqlite_insert(TopicClassification).values(**values)
                statement = (
                    statement.on_conflict_do_update(
                        index_elements=[TopicClassification.question_id],
                        set_={"labels": statement.excluded.labels, "classified_at": func.current_timestamp()},
                    ) if replace_existing else statement.on_conflict_do_nothing(
                        index_elements=[TopicClassification.question_id]
                    )
                )
            else:
                raise RuntimeError(f"Unsupported topic repository dialect: {dialect}")
            result = await self.session.execute(statement)
            if question_id in existing:
                changed += int(replace_existing)
            elif result.rowcount:
                changed += 1
        await self.session.flush()
        return changed

    async def summary(self) -> dict:
        total = await self.session.scalar(select(func.count()).select_from(LowConfidenceQuestion))
        results = (await self.session.execute(
            select(TopicClassification.labels, TopicClassification.classified_at)
        )).all()
        counts = {label: 0 for label in self.taxonomy.labels}
        for labels, _ in results:
            for label in labels:
                if label in counts:
                    counts[label] += 1
        classified = len(results)
        return {
            "total_questions": total,
            "classified_questions": classified,
            "pending_questions": total - classified,
            "label_assignments": sum(counts.values()),
            "counts": [{"label": label, "count": count} for label, count in counts.items()],
            "last_classified_at": max((at for _, at in results), default=None),
        }

    async def questions(self, label: str, limit: int, offset: int) -> dict:
        if label and label not in self.taxonomy.labels:
            raise ValueError("Unknown topic label")
        if limit < 1 or offset < 0:
            raise ValueError("limit must be positive and offset nonnegative")
        predicate = None
        if label:
            if self.session.bind.dialect.name == "mysql":
                predicate = func.json_contains(TopicClassification.labels, json.dumps(label, ensure_ascii=False)) == 1
            else:
                elements = func.json_each(TopicClassification.labels).table_valued("value")
                predicate = select(1).select_from(elements).where(elements.c.value == label).exists()
        joined = select(LowConfidenceQuestion, TopicClassification).join(
            TopicClassification, TopicClassification.question_id == LowConfidenceQuestion.id
        )
        count_query = select(func.count()).select_from(LowConfidenceQuestion).join(
            TopicClassification, TopicClassification.question_id == LowConfidenceQuestion.id
        )
        if predicate is not None:
            joined = joined.where(predicate)
            count_query = count_query.where(predicate)
        total = await self.session.scalar(count_query)
        matched = (await self.session.execute(
            joined.order_by(LowConfidenceQuestion.created_at, LowConfidenceQuestion.id)
            .limit(limit).offset(offset)
        )).all()
        items = [
            {
                "question_id": question.id,
                "raw_question": question.raw_question,
                "labels": topic.labels,
                "classified_at": topic.classified_at,
                "source": question.source,
                "matched_review_id": question.matched_review_id,
            }
            for question, topic in matched
        ]
        return {"total": total, "items": items}
