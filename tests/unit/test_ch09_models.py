import pytest
from sqlalchemy import UniqueConstraint, create_engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.database import Base
from app.models import db_models


def test_ch09_models_expose_required_columns_indexes_and_foreign_keys():
    BackgroundJob = getattr(db_models, "BackgroundJob", None)
    EvalRun = getattr(db_models, "EvalRun", None)
    LowConfidenceQuestion = getattr(db_models, "LowConfidenceQuestion")
    Message = getattr(db_models, "Message")
    ReviewQueue = getattr(db_models, "ReviewQueue", None)
    assert BackgroundJob is not None
    assert EvalRun is not None
    assert ReviewQueue is not None
    expected = {
        "messages": {"source_user_message_id", "retrieved_chunks"},
        "low_confidence_questions": {
            "retrieved_chunks", "matched_review_id", "source_message_id",
            "processing_status", "processing_attempts", "next_attempt_at",
            "processing_lease_until", "processing_error",
        },
        "review_queue": {
            "normalized_question", "ai_suggested_answer", "occurrence_count",
            "review_status", "approved_answer", "created_at", "updated_at",
            "approved_category", "publish_status", "published_chunk_id", "publish_error",
        },
        "eval_runs": {"triggered_by", "dataset_size", "metrics", "created_at"},
        "background_jobs": {
            "job_type", "payload", "trigger_source", "status", "attempts",
            "available_at", "lease_owner", "lease_until", "idempotency_key",
            "error_summary", "created_at", "updated_at", "started_at", "completed_at",
        },
    }
    for table_name, columns in expected.items():
        assert columns <= set(Base.metadata.tables[table_name].columns.keys())

    lcq = LowConfidenceQuestion.__table__
    assert {"idx_lcq_processing_available"} <= {
        index.name for index in lcq.indexes
    }
    assert {"uk_lcq_source_message"} == {
        constraint.name for constraint in lcq.constraints if isinstance(constraint, UniqueConstraint)
    }
    assert any(
        fk.target_fullname == "review_queue.id" and fk.ondelete == "SET NULL"
        for fk in lcq.foreign_keys
    )
    assert any(
        fk.target_fullname == "knowledge_chunks.id" and fk.ondelete == "SET NULL"
        for fk in ReviewQueue.__table__.foreign_keys
    )
    assert "idx_job_claim" in {index.name for index in BackgroundJob.__table__.indexes}
    assert "idx_eval_created_at" in {index.name for index in EvalRun.__table__.indexes}
    assert Message.__table__.c.retrieved_chunks.nullable


def test_source_message_id_unique_constraint_allows_null_but_deduplicates_feedback():
    LowConfidenceQuestion = getattr(db_models, "LowConfidenceQuestion")
    engine = create_engine("sqlite:///:memory:")
    Base.metadata.create_all(engine)
    with Session(engine) as session:
        session.add_all(
            [
                LowConfidenceQuestion(raw_question="a", source="self_check"),
                LowConfidenceQuestion(raw_question="b", source="self_check"),
            ]
        )
        session.commit()

        session.add(
            LowConfidenceQuestion(
                raw_question="feedback", source="user_feedback", source_message_id=44
            )
        )
        session.commit()
        session.add(
            LowConfidenceQuestion(
                raw_question="duplicate", source="user_feedback", source_message_id=44
            )
        )
        with pytest.raises(IntegrityError):
            session.commit()


def test_review_and_eval_enum_contracts_are_preserved():
    ReviewQueue = getattr(db_models, "ReviewQueue", None)
    EvalRun = getattr(db_models, "EvalRun", None)
    LowConfidenceQuestion = getattr(db_models, "LowConfidenceQuestion")
    assert ReviewQueue is not None and EvalRun is not None
    review_enum = ReviewQueue.__table__.c.review_status.type
    eval_enum = EvalRun.__table__.c.triggered_by.type
    assert tuple(review_enum.enums) == ("待审", "通过", "驳回")
    assert tuple(eval_enum.enums) == ("定时", "手动")
    assert tuple(LowConfidenceQuestion.__table__.c.processing_status.type.enums) == (
        "pending", "processing", "failed", "done"
    )
