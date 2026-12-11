import pytest
from sqlalchemy import func, select

from tests.integration.test_review_admin_api import admin_client
from app.models.db_models import KnowledgeChunk, BackgroundJob

HEADERS = {'X-Admin-Token': 'test-admin-secret'}


@pytest.mark.asyncio
async def test_knowledge_auth_filters_detail_and_pagination(admin_client):
    client, factory = admin_client
    async with factory.begin() as db:
        db.add_all([
            KnowledgeChunk(category='配送', questions='邮费多少', answer='运费说明', vectorize_status='done'),
            KnowledgeChunk(category='售后', questions='保修流程', answer='维修说明'),
        ])
    assert (await client.get('/api/admin/knowledge')).status_code == 401
    data = (await client.get('/api/admin/knowledge?q=邮费&limit=1', headers=HEADERS)).json()
    assert data['total'] == 1
    assert data['items'][0]['questions'] == '邮费多少'
    assert set(data['categories']) == {'配送', '售后'}
    assert data['counts'] == {'total': 2, 'done': 1, 'pending': 1}
    item = data['items'][0]
    assert (await client.get(f"/api/admin/knowledge/{item['id']}", headers=HEADERS)).json()['answer'] == '运费说明'
    assert (await client.get('/api/admin/knowledge/999', headers=HEADERS)).status_code == 404
    assert (await client.get('/api/admin/knowledge?offset=-1', headers=HEADERS)).status_code == 422
    assert (await client.get('/api/admin/knowledge?category=售后', headers=HEADERS)).json()['total'] == 1


@pytest.mark.asyncio
async def test_manual_knowledge_is_atomic_idempotent_and_queued(admin_client):
    client, factory = admin_client
    payload = {'category': '护理', 'questions': '如何清洁猫砂盆？', 'answer': '先断电后按产品说明清洁。'}
    first = await client.post('/api/admin/knowledge', headers=HEADERS, json=payload)
    assert first.status_code == 200
    again = await client.post('/api/admin/knowledge', headers=HEADERS, json=payload)
    assert again.json()['chunk_id'] == first.json()['chunk_id']
    async with factory() as db:
        assert await db.scalar(select(func.count(KnowledgeChunk.id))) == 1
        assert await db.scalar(select(func.count(BackgroundJob.id))) == 1
        row = await db.get(KnowledgeChunk, first.json()['chunk_id'])
        job = await db.scalar(select(BackgroundJob))
        assert row.vectorize_status == 'pending' and row.vector_id is None
        assert row.content_type == 'faq'
        assert job.job_type == 'vectorize_pending'
        assert job.payload['chunk_id'] == row.id
    for field in payload:
        invalid = {**payload, field: ' '}
        assert (await client.post('/api/admin/knowledge', headers=HEADERS, json=invalid)).status_code == 422


@pytest.mark.asyncio
async def test_manual_knowledge_rolls_back_chunk_when_queue_fails(admin_client, monkeypatch):
    from app.repositories.background_job_repo import BackgroundJobRepository
    client, factory = admin_client
    async def fail(*args, **kwargs):
        raise RuntimeError('queue failed')
    monkeypatch.setattr(BackgroundJobRepository, 'enqueue', fail)
    with pytest.raises(RuntimeError, match='queue failed'):
        await client.post('/api/admin/knowledge', headers=HEADERS, json={'category': 'a', 'questions': 'q', 'answer': 'a'})
    async with factory() as db:
        assert await db.scalar(select(func.count(KnowledgeChunk.id))) == 0
