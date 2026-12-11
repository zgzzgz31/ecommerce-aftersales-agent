from datetime import datetime, timedelta, timezone

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.knowledge.generation_control import KnowledgeGenerationController
from app.knowledge.schemas import KnowledgeEvidence, KnowledgeToolResult
from app.models.db_models import (
    BackgroundJob,
    Conversation,
    EvalRun,
    KnowledgeChunk,
    LowConfidenceQuestion,
    Message,
    ReviewQueue,
)
from app.repositories.low_confidence_repo import LowConfidenceRepository


@pytest_asyncio.fixture
async def database():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    yield factory
    await engine.dispose()


class FakeSelfCheck:
    async def ainvoke(self, _messages):
        from langchain_core.messages import AIMessage

        return AIMessage(content='{"useful": false, "reason": "weak_evidence"}')


class FakeNormalizer:
    async def normalize(self, question, _evidence, _candidates=None):
        from app.knowledge.review_normalization import NormalizedReviewQuestion

        return NormalizedReviewQuestion(
            normalized_question="What is the supported warranty period?",
            suggested_answer="Check the product page for its warranty period.",
            duplicate_candidate_id=None,
        )


class FakeRuntime:
    def __init__(self):
        self.fail_next = True
        self.index = {}
        self.calls = 0

    async def upsert(self, items):
        self.calls += 1
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("fake runtime unavailable")
        self.index.update({item.id: item.text for item in items})
        return [item.id for item in items]

    def search(self, question):
        return [text for text in self.index.values() if question.lower() in text.lower()]


@pytest.mark.asyncio
async def test_ch09_feedback_review_publish_evaluation_and_usage_acceptance(database, monkeypatch):
    from app.api.admin_routes import router as admin_router
    from app.api.routes import router as api_router, submit_feedback
    from app.config import settings
    from app.jobs.runner import create_job_runner, process_low_confidence_batch
    from app.knowledge.vectorization import PendingVectorizer
    from app.models.schemas import FeedbackRequest
    from app.repositories.eval_run_repo import EvalRunRepository
    from app.services.evaluation_job_service import EvaluationJobService
    from app.workflow.nodes import confidence_gate
    from types import SimpleNamespace
    from app.observability.metrics import LangfuseMetricsClient

    monkeypatch.setattr(settings, "admin_token", None, raising=False)
    monkeypatch.setattr(settings, "langfuse_host", "http://langfuse.test", raising=False)
    monkeypatch.setattr(settings, "langfuse_public_key", "public-test", raising=False)
    monkeypatch.setattr(settings, "langfuse_secret_key", "secret-test", raising=False)

    async with database.begin() as session:
        conversation = Conversation(session_id="ch09-acceptance", user_id="visitor-1")
        session.add(conversation)
        await session.flush()
        conversation_id = conversation.id
        user_rows = []
        assistant_rows = []
        for question, answer, snapshot in (
            ("unknown retrieval question", "I cannot verify that.", [{"chunk_id": 31, "score": 0.12, "answer": "policy"}]),
            ("weak evidence question", "I cannot verify that.", [{"chunk_id": 32, "score": 0.31, "answer": "limited policy"}]),
            ("feedback question", "I cannot verify that.", [{"chunk_id": 33, "score": 0.76, "answer": "product policy"}]),
        ):
            user = Message(conversation_id=conversation_id, role="user", content=question)
            session.add(user)
            await session.flush()
            assistant = Message(
                conversation_id=conversation_id,
                role="assistant",
                content=answer,
                source_user_message_id=user.id,
                retrieved_chunks=snapshot,
            )
            session.add(assistant)
            await session.flush()
            user_rows.append(user.id)
            assistant_rows.append(assistant.id)

    evidence = KnowledgeEvidence(
        citation=1,
        chunk_id=31,
        score=0.12,
        section_path="Warranty",
        content_type="policy",
        question="unknown retrieval question",
        answer="policy",
    )
    weak_evidence = KnowledgeEvidence(
        citation=1,
        chunk_id=32,
        score=0.31,
        section_path="Warranty",
        content_type="policy",
        question="weak evidence question",
        answer="limited policy",
    )
    async with database.begin() as session:
        low_result = KnowledgeToolResult(
            status="low_confidence", canonical_query="unknown", reason="no_match", evidence=[evidence]
        )
        low_score_update = await confidence_gate(
            {
                "knowledge_result": low_result.model_dump(mode="json"),
                "conversation_id": conversation_id,
                "raw_message": "unknown retrieval question",
            },
            SimpleNamespace(low_confidence_repository=LowConfidenceRepository(session)),
        )
        assert low_score_update["evidence_snapshot"][0]["chunk_id"] == 31
        controller = KnowledgeGenerationController(FakeSelfCheck(), LowConfidenceRepository(session))
        self_check_decision = await controller.decide(
            "weak evidence question",
            conversation_id,
            [KnowledgeToolResult(status="ok", canonical_query="warranty", evidence=[weak_evidence]).model_dump_json()],
        )
        assert self_check_decision.kind == "refuse"

    # Thumbs-down feedback is keyed to the assistant row and resolves its linked user question.
    async with database() as session:
        await submit_feedback(
            FeedbackRequest(message_id=assistant_rows[2], rating="down", visitor_id="visitor-1"),
            session,
        )
    async with database() as session:
        await submit_feedback(
            FeedbackRequest(message_id=assistant_rows[2], rating="down", visitor_id="visitor-1"),
            session,
        )
        rows = list((await session.scalars(select(LowConfidenceQuestion).order_by(LowConfidenceQuestion.id))).all())
        assert len([row for row in rows if row.source == "user_feedback"]) == 1
        feedback_row = next(row for row in rows if row.source == "user_feedback")
        assert feedback_row.raw_question == "feedback question"
        assert feedback_row.source_message_id == assistant_rows[2]
        assert feedback_row.retrieved_chunks[0]["chunk_id"] == 33

    async with database() as session:
        rows = list((await session.scalars(select(LowConfidenceQuestion).order_by(LowConfidenceQuestion.id))).all())
        assert {row.source for row in rows} == {"retrieval_low_conf", "self_check", "user_feedback"}
        assert [row.retrieved_chunks[0]["chunk_id"] for row in rows] == [31, 32, 33]

    # A repeated successful worker pass cannot increment a merged question twice.
    assert (await process_low_confidence_batch(database, FakeNormalizer())).processed == 3
    assert (await process_low_confidence_batch(database, FakeNormalizer())).processed == 0
    async with database() as session:
        review = await session.scalar(select(ReviewQueue))
        assert review.occurrence_count == 3
        review_id = review.id

    app = FastAPI()
    app.include_router(api_router)
    app.include_router(admin_router)

    async def override_get_db():
        async with database() as session:
            yield session

    app.dependency_overrides[get_db] = override_get_db
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        assert (await client.get("/api/admin/reviews")).status_code == 503
        monkeypatch.setattr(settings, "admin_token", "", raising=False)
        assert (await client.get("/api/admin/reviews")).status_code == 503
        monkeypatch.setattr(settings, "admin_token", "acceptance-secret", raising=False)
        assert (await client.get("/api/admin/reviews")).status_code == 401
        assert (await client.get("/api/admin/reviews", headers={"X-Admin-Token": "wrong"})).status_code == 401
        assert (await client.get("/api/admin/reviews?admin_token=acceptance-secret")).status_code == 401
        headers = {"X-Admin-Token": "acceptance-secret"}
        review_detail = await client.get(f"/api/admin/reviews/{review_id}", headers=headers)
        assert review_detail.status_code == 200
        assert len(review_detail.json()["evidence"]) == 3
        approved = await client.post(
            f"/api/admin/reviews/{review_id}/approve",
            headers=headers,
            json={"approved_category": "support", "approved_answer": "Warranty varies by product; see its product page.", "review_checks": {"not_junk": True, "timely": True, "worth_keeping": True}},
        )
        approved_again = await client.post(
            f"/api/admin/reviews/{review_id}/approve",
            headers=headers,
            json={"approved_category": "support", "approved_answer": "Warranty varies by product; see its product page.", "review_checks": {"not_junk": True, "timely": True, "worth_keeping": True}},
        )
        assert approved.status_code == 200
        assert approved_again.status_code == 200
        assert approved.json()["chunk_id"] == approved_again.json()["chunk_id"]

    runtime = FakeRuntime()
    vectorizer = PendingVectorizer(database, runtime, batch_size=10)
    runner = create_job_runner(database, vectorizer=vectorizer)
    assert await runner.run_once() is True
    async with database() as session:
        review = await session.get(ReviewQueue, review_id)
        chunk = await session.get(KnowledgeChunk, review.published_chunk_id)
        job = await session.scalar(select(BackgroundJob).where(BackgroundJob.job_type == "vectorize_pending"))
        assert review.publish_status == "failed"
        assert job.status == "queued"
        assert chunk.vectorize_status == "pending"
    async with database.begin() as session:
        job = await session.scalar(select(BackgroundJob).where(BackgroundJob.job_type == "vectorize_pending"))
        job.available_at = datetime.utcnow() - timedelta(seconds=1)
    assert await runner.run_once() is True
    async with database() as session:
        review = await session.get(ReviewQueue, review_id)
        chunk = await session.get(KnowledgeChunk, review.published_chunk_id)
        assert review.publish_status == "done"
        assert chunk.vectorize_status == "done"
        assert runtime.search("supported warranty")
        assert await session.scalar(select(func.count(KnowledgeChunk.id))) == 1

    async def fake_evaluator(_payload):
        return object(), 2, {"answerable_recall": 0.9, "unknown_refusal_rate": 1.0}

    evaluator = EvaluationJobService(database, evaluator=fake_evaluator)
    first_eval = await evaluator.run({"triggered_by": "manual"})
    second_eval = await evaluator.run({"triggered_by": "manual"})
    async with database.begin() as session:
        trend = await EvalRunRepository(session).list_recent(10)
        assert [run.id for run in trend[:2]] == [second_eval["eval_run_id"], first_eval["eval_run_id"]]
        assert await session.scalar(select(func.count(EvalRun.id))) == 2

    observations = [
        {"id": "root", "traceId": "t1", "type": "SPAN", "metadata": {"intent": "product_qa"}},
        {"id": "g1", "traceId": "t1", "type": "GENERATION", "usageDetails": {"input": 12, "output": 5}},
        {"id": "g2", "traceId": "t1", "type": "GENERATION", "usageDetails": {"input": 3, "output": 2, "total": 8}},
        {"id": "root2", "traceId": "t2", "type": "SPAN", "metadata": {"intent": "refund"}},
        {"id": "g3", "traceId": "t2", "type": "GENERATION", "usageDetails": {"input": 7, "output": 4}},
    ]

    async def fake_langfuse(request):
        assert request.headers.get("authorization", "").startswith("Basic ")
        return httpx.Response(200, json={"data": observations, "meta": {"nextCursor": None}})

    usage = await LangfuseMetricsClient(
        "http://langfuse.test", "public-test", "secret-test", transport=httpx.MockTransport(fake_langfuse)
    ).aggregate_usage(datetime(2026, 10, 1, tzinfo=timezone.utc), datetime(2026, 10, 2, tzinfo=timezone.utc))
    assert usage == [
        {"intent": "product_qa", "input_tokens": 15, "output_tokens": 7, "total_tokens": 25, "cost": None},
        {"intent": "refund", "input_tokens": 7, "output_tokens": 4, "total_tokens": 11, "cost": None},
    ]
