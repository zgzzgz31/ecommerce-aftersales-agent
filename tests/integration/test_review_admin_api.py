import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool
from fastapi import FastAPI

from app.database import Base, get_db
from app.models.db_models import BackgroundJob, Conversation, KnowledgeChunk, LowConfidenceQuestion, Message, ReviewQueue

REVIEW_CHECKS = {'not_junk': True, 'timely': True, 'worth_keeping': True}


@pytest.mark.asyncio
async def test_unresolved_editor_notes_cannot_be_published_as_customer_policy(admin_client):
    client,factory=admin_client
    async with factory.begin() as db:
        db.add(ReviewQueue(id=610,normalized_question='如何申请退货？'))
    r=await client.post('/api/admin/reviews/610/approve',headers={'X-Admin-Token':'test-admin-secret'},
        json={'approved_category':'退换货','approved_answer':'请按页面操作。期限需由审核人依据平台规则核实后补充，草稿不应视为正式承诺。',
              'review_checks':REVIEW_CHECKS})
    assert r.status_code==422
    assert '核实' in r.json()['detail']
    async with factory() as db:
        assert (await db.get(ReviewQueue,610)).review_status=='待审'
        assert await db.scalar(select(func.count(KnowledgeChunk.id)))==0


@pytest.mark.asyncio
async def test_recheck_uses_original_question_and_never_publishes_or_changes_review(admin_client, monkeypatch):
    from app.api import admin_routes
    from app.knowledge.schemas import KnowledgeToolResult, KnowledgeEvidence
    client, factory = admin_client
    asked = []
    class Retrieval:
        def __init__(self, **kwargs): pass
        async def query(self, question):
            asked.append(question)
            return KnowledgeToolResult(status='ok', canonical_query=question, evidence=[KnowledgeEvidence(
                citation=1, chunk_id=8, score=0.91, section_path='政策 > 保修',
                content_type='policy', question='商品有质保吗？', answer='电子产品1年保修。')])
    monkeypatch.setattr(admin_routes, 'RetrievalService', Retrieval, raising=False)
    async with factory.begin() as db:
        db.add(ReviewQueue(id=601, normalized_question='保修期限是什么？'))
        await db.flush()
        db.add(LowConfidenceQuestion(raw_question='电子产品保修期是多久',
            source='retrieval_low_conf', matched_review_id=601))
    response = await client.post('/api/admin/reviews/601/recheck', headers={'X-Admin-Token':'test-admin-secret'})
    assert response.status_code == 200
    assert asked == ['电子产品保修期是多久']
    assert response.json()['status'] == 'ok'
    assert response.json()['evidence'][0]['chunk_id'] == 8
    async with factory() as db:
        assert (await db.get(ReviewQueue, 601)).review_status == '待审'
        assert await db.scalar(select(func.count(KnowledgeChunk.id))) == 0


@pytest.mark.asyncio
async def test_reviews_show_unprocessed_pool_separately_from_review_count(admin_client):
    client, factory = admin_client
    async with factory.begin() as session:
        session.add_all([
            LowConfidenceQuestion(raw_question='等待整理', source='self_check'),
            LowConfidenceQuestion(raw_question='正在整理', source='self_check', processing_status='processing', processing_attempts=1),
            LowConfidenceQuestion(raw_question='等待重试', source='self_check', processing_attempts=2),
            LowConfidenceQuestion(raw_question='达到重试上限', source='self_check', processing_status='failed', processing_attempts=5),
        ])
    response = await client.get('/api/admin/reviews', headers={'X-Admin-Token': 'test-admin-secret'})
    assert response.status_code == 200
    assert response.json()['processing'] == {'pending': 1, 'processing': 1, 'retrying': 1, 'failed': 1, 'total': 4}
    assert response.json()['counts']['全部'] == 0


@pytest.mark.asyncio
async def test_review_filters_counts_and_frequency_order(admin_client):
    client, factory = admin_client
    async with factory.begin() as session:
        session.add_all([
            ReviewQueue(id=501, normalized_question='一次', occurrence_count=1),
            ReviewQueue(id=502, normalized_question='高频', occurrence_count=9),
            ReviewQueue(id=503, normalized_question='已过', review_status='通过'),
            ReviewQueue(id=504, normalized_question='已驳', review_status='驳回'),
        ])
    headers = {'X-Admin-Token': 'test-admin-secret'}
    pending = (await client.get('/api/admin/reviews', headers=headers)).json()
    assert [row['id'] for row in pending['items']] == [502, 501]
    assert pending['counts'] == {'待审': 2, '通过': 1, '驳回': 1, '全部': 4}
    approved = (await client.get('/api/admin/reviews?status=通过', headers=headers)).json()
    assert [row['id'] for row in approved['items']] == [503]
    assert len((await client.get('/api/admin/reviews?status=全部', headers=headers)).json()['items']) == 4
    assert (await client.get('/api/admin/reviews?status=invalid', headers=headers)).status_code == 422


@pytest.mark.asyncio
async def test_approval_requires_three_human_checks_before_publication(admin_client):
    client, factory = admin_client
    async with factory.begin() as session:
        session.add(ReviewQueue(id=505, normalized_question='需审核'))
    headers = {'X-Admin-Token': 'test-admin-secret'}
    base = {'approved_category': '政策', 'approved_answer': '人工核准答案'}
    for checks in (None, {}, {**REVIEW_CHECKS, 'timely': False}, {**REVIEW_CHECKS, 'not_junk': 'true'}, {**REVIEW_CHECKS, 'not_junk': 1}):
        payload = dict(base)
        if checks is not None:
            payload['review_checks'] = checks
        response = await client.post('/api/admin/reviews/505/approve', headers=headers, json=payload)
        assert response.status_code == 422
    async with factory() as session:
        assert await session.scalar(select(func.count(KnowledgeChunk.id))) == 0


@pytest_asyncio.fixture
async def admin_client(monkeypatch):
    from app.api.admin_routes import router
    from app.config import settings

    engine = create_async_engine("sqlite+aiosqlite:///:memory:", poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async def override_get_db():
        async with factory() as session:
            try:
                yield session
                await session.commit()
            except Exception:
                await session.rollback()
                raise

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(settings, "admin_token", "test-admin-secret", raising=False)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        yield client, factory
    await engine.dispose()


@pytest.mark.asyncio
async def test_admin_review_apis_protect_and_publish_once(admin_client):
    client, factory = admin_client
    async with factory.begin() as session:
        review = ReviewQueue(
            normalized_question="保固多久？",
            ai_suggested_answer="原始建議",
            occurrence_count=2,
        )
        session.add(review)
        await session.flush()
        review_id = review.id
        session.add_all(
            [
                LowConfidenceQuestion(
                    raw_question="保固有幾年？", source="retrieval_low_conf",
                    reason="low score", retrieved_chunks=[{"chunk_id": 8, "score": 0.2, "title": "保固"}],
                    matched_review_id=review_id,
                ),
                LowConfidenceQuestion(
                    raw_question="保固有幾年？", source="self_check", reason="low score",
                    retrieved_chunks=[{"token": "must-not-leak"}], matched_review_id=review_id,
                ),
            ]
        )

    denied = await client.get("/api/admin/reviews")
    query_credential = await client.get("/api/admin/reviews?admin_token=test-admin-secret")
    body_credential = await client.post(
        f"/api/admin/reviews/{review_id}/approve", json={
            "admin_token": "test-admin-secret", "approved_category": "售后", "approved_answer": "保修一年"
        }
    )
    assert denied.status_code == query_credential.status_code == body_credential.status_code == 401

    headers = {"X-Admin-Token": "test-admin-secret"}
    listing = await client.get("/api/admin/reviews", headers=headers)
    detail = await client.get(f"/api/admin/reviews/{review_id}", headers=headers)
    assert listing.status_code == detail.status_code == 200
    assert len(listing.json()["items"]) == 1
    rendered = str(listing.json()) + str(detail.json())
    assert "must-not-leak" not in rendered
    assert "token" not in rendered.lower()
    evidence = [{key: value for key, value in source.items() if key not in {"id", "created_at", "conversation_id"}} for source in detail.json()["evidence"]]
    assert evidence == [
        {
            "raw_question": "保固有幾年？",
            "source": "retrieval_low_conf",
            "reason": "low score",
            "retrieved_chunks": [{"chunk_id": 8, "score": 0.2}],
            "evidence_status": "captured",
        },
        {
            "raw_question": "保固有幾年？",
            "source": "self_check",
            "reason": "low score",
            "retrieved_chunks": [],
            "evidence_status": "not_saved",
        },
    ]

    approved = await client.post(
        f"/api/admin/reviews/{review_id}/approve", headers=headers,
        json={"approved_category": "售后", "approved_answer": "保修一年", "review_checks": REVIEW_CHECKS},
    )
    repeated = await client.post(
        f"/api/admin/reviews/{review_id}/approve", headers=headers,
        json={"approved_category": "售后", "approved_answer": "保修一年", "review_checks": REVIEW_CHECKS},
    )
    assert approved.status_code == repeated.status_code == 200
    assert approved.json()["chunk_id"] == repeated.json()["chunk_id"]
    async with factory() as session:
        assert await session.scalar(select(func.count(KnowledgeChunk.id))) == 1
        assert await session.scalar(select(func.count(BackgroundJob.id))) == 1
        job = await session.scalar(select(BackgroundJob))
        chunk = await session.scalar(select(KnowledgeChunk))
        persisted_review = await session.get(ReviewQueue, review_id)
        assert job.job_type == "vectorize_pending"
        assert job.idempotency_key == f"vectorize_review:{review_id}"
        assert chunk.vectorize_status == "pending"
        assert chunk.vector_id is None
        assert persisted_review.review_status == ReviewQueue.__table__.c.review_status.type.enums[1]
        assert persisted_review.publish_status == "pending"


@pytest.mark.asyncio
async def test_admin_reject_does_not_publish_and_approve_validates_bounds(admin_client):
    client, factory = admin_client
    async with factory.begin() as session:
        session.add_all(
            [
                ReviewQueue(id=71, normalized_question="reject", ai_suggested_answer="suggestion"),
                ReviewQueue(id=72, normalized_question="approve", ai_suggested_answer="suggestion"),
            ]
        )
    headers = {"X-Admin-Token": "test-admin-secret"}

    blank = await client.post(
        "/api/admin/reviews/72/approve", headers=headers,
        json={"approved_category": " ", "approved_answer": "answer"},
    )
    oversized = await client.post(
        "/api/admin/reviews/72/approve", headers=headers,
        json={"approved_category": "x" * 256, "approved_answer": "answer"},
    )
    oversized_answer = await client.post(
        "/api/admin/reviews/72/approve", headers=headers,
        json={"approved_category": "support", "approved_answer": "x" * 10001},
    )
    rejected = await client.post("/api/admin/reviews/71/reject", headers=headers)
    assert blank.status_code == oversized.status_code == oversized_answer.status_code == 422
    assert rejected.status_code == 200
    async with factory() as session:
        rejected_row = await session.get(ReviewQueue, 71)
        assert rejected_row.review_status == ReviewQueue.__table__.c.review_status.type.enums[2]
        assert rejected_row.publish_status == "not_requested"
        assert await session.scalar(select(func.count(KnowledgeChunk.id))) == 0
        assert await session.scalar(select(func.count(BackgroundJob.id))) == 0


@pytest.mark.asyncio
async def test_review_detail_recovers_legacy_evidence_only_for_unique_exact_user_turn(admin_client):
    client, factory = admin_client
    async with factory.begin() as session:
        conversation = Conversation(session_id="legacy-evidence-session")
        review = ReviewQueue(normalized_question="旧问题", ai_suggested_answer="示例")
        session.add_all([conversation, review])
        await session.flush()
        session.add_all([
            LowConfidenceQuestion(
                conversation_id=conversation.id,
                raw_question="历史原话",
                source="retrieval_low_conf",
                matched_review_id=review.id,
                retrieved_chunks=None,
            ),
            Message(conversation_id=conversation.id, role="user", content="历史原话"),
            Message(
                conversation_id=conversation.id,
                role="tool",
                tool_name="query_faq",
                content='{"status":"low_confidence","evidence":[{"chunk_id":41,"score":0.2,"question":"旧 FAQ","answer":"旧答案","internal":"must-not-leak"}]}',
            ),
        ])
        review_id = review.id

    detail = await client.get(
        f"/api/admin/reviews/{review_id}", headers={"X-Admin-Token": "test-admin-secret"}
    )
    assert detail.status_code == 200
    source = detail.json()["evidence"][0]
    assert source["evidence_status"] == "recovered_from_history"
    assert source["retrieved_chunks"] == [
        {"chunk_id": 41, "score": 0.2, "question": "旧 FAQ", "answer": "旧答案"}
    ]


@pytest.mark.asyncio
async def test_review_detail_does_not_guess_between_duplicate_historical_user_turns(admin_client):
    client, factory = admin_client
    async with factory.begin() as session:
        conversation = Conversation(session_id="ambiguous-legacy-session")
        review = ReviewQueue(normalized_question="重复问题", ai_suggested_answer="示例")
        session.add_all([conversation, review])
        await session.flush()
        session.add_all([
            LowConfidenceQuestion(
                conversation_id=conversation.id,
                raw_question="相同原话",
                source="retrieval_low_conf",
                matched_review_id=review.id,
            ),
            Message(conversation_id=conversation.id, role="user", content="相同原话"),
            Message(
                conversation_id=conversation.id, role="tool", tool_name="query_faq",
                content='{"evidence":[{"chunk_id":51,"answer":"第一轮"}]}',
            ),
            Message(conversation_id=conversation.id, role="user", content="相同原话"),
            Message(
                conversation_id=conversation.id, role="tool", tool_name="query_faq",
                content='{"evidence":[{"chunk_id":52,"answer":"第二轮"}]}',
            ),
        ])
        review_id = review.id

    detail = await client.get(
        f"/api/admin/reviews/{review_id}", headers={"X-Admin-Token": "test-admin-secret"}
    )
    assert detail.status_code == 200
    source = detail.json()["evidence"][0]
    assert source["evidence_status"] == "ambiguous_history"
    assert source["retrieved_chunks"] == []


@pytest.mark.asyncio
async def test_review_detail_follows_feedback_source_id_to_its_user_message(admin_client):
    client, factory = admin_client
    async with factory.begin() as session:
        conversation = Conversation(session_id="feedback-source-session")
        review = ReviewQueue(normalized_question="反馈来源问题", ai_suggested_answer="示例")
        session.add_all([conversation, review])
        await session.flush()
        user = Message(conversation_id=conversation.id, role="user", content="反馈来源原话")
        session.add(user)
        await session.flush()
        session.add(Message(
            conversation_id=conversation.id,
            role="tool",
            tool_name="query_faq",
            content='{"evidence":[{"chunk_id":61,"score":0.4,"answer":"检索证据"}]}',
        ))
        assistant = Message(
            conversation_id=conversation.id,
            role="assistant",
            content="回答",
            source_user_message_id=user.id,
        )
        session.add(assistant)
        await session.flush()
        session.add(LowConfidenceQuestion(
            conversation_id=conversation.id,
            raw_question="反馈来源原话",
            source="user_feedback",
            source_message_id=assistant.id,
            matched_review_id=review.id,
        ))
        review_id = review.id

    detail = await client.get(
        f"/api/admin/reviews/{review_id}", headers={"X-Admin-Token": "test-admin-secret"}
    )
    assert detail.status_code == 200
    source = detail.json()["evidence"][0]
    assert source["evidence_status"] == "recovered_from_history"
    assert source["retrieved_chunks"][0]["chunk_id"] == 61
