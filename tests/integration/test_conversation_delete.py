"""Permanent deletion removes owned records, preserving shared knowledge."""
import pytest
import pytest_asyncio
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import event, select, func
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from app.database import Base, get_db
from app.models.db_models import (Conversation, Message, ConversationSummary, Ticket,
    LowConfidenceQuestion, ReviewQueue, KnowledgeChunk, ToolAuditLog, QaExtractionStaging,
    KnowledgeJobCheckpoint, ReturnApplication, TopicClassification)
from app.repositories.topic_classification_repo import TopicClassificationRepository


@pytest_asyncio.fixture
async def deletion_client(monkeypatch):
    from app.api import routes
    engine = create_async_engine('sqlite+aiosqlite:///:memory:', poolclass=StaticPool)
    @event.listens_for(engine.sync_engine, 'connect')
    def foreign_keys(connection, _):
        connection.execute('PRAGMA foreign_keys=ON')
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async def get_test_db():
        async with factory() as db:
            try:
                yield db
                await db.commit()
            except BaseException:
                await db.rollback()
                raise
    cleared = []
    async def clear(conversation_id, session_id):
        cleared.append((conversation_id, session_id))
    monkeypatch.setattr(routes.chat_service, 'delete_conversation_state', clear, raising=False)
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[get_db] = get_test_db
    async with AsyncClient(transport=ASGITransport(app), base_url='http://test') as client:
        yield client, factory, cleared
    await engine.dispose()


async def seed(factory):
    async with factory.begin() as db:
        db.add_all([Conversation(id=801,session_id='delete-me',user_id='owner'),
                    Conversation(id=802,session_id='keep-me',user_id='another')])
        db.add(KnowledgeChunk(id=900,category='policy',questions='保修',answer='一年',vectorize_status='done'))
        await db.flush()
        db.add_all([ReviewQueue(id=901,normalized_question='唯一未发布'),
            ReviewQueue(id=902,normalized_question='共享缺口',occurrence_count=2),
            ReviewQueue(id=903,normalized_question='已核准',review_status='通过',published_chunk_id=900)])
        await db.flush()
        db.add_all([LowConfidenceQuestion(conversation_id=801,raw_question='原话',source='self_check',matched_review_id=i) for i in (901,902,903)])
        db.add(LowConfidenceQuestion(conversation_id=802,raw_question='别人的问题',source='self_check',matched_review_id=902))
        db.add_all([Message(conversation_id=i,role='user',content='你好') for i in (801,802)])
        db.add(ConversationSummary(conversation_id=801,seq=1,from_msg_id=1,upto_msg_id=2,content='摘要'))
        db.add(Ticket(conversation_id=801,ticket_no='DELETE-TEST',description='测试工单',ticket_type='other'))
        db.add(ToolAuditLog(conversation_id=801,tool_call_id='test-call',tool_name='query_order',tool_source='builtin',status='成功',duration_ms=2))
        db.add(QaExtractionStaging(batch_no='test',source_ref='801',category='policy',question='问',answer='答'))
        db.add(KnowledgeJobCheckpoint(task_name='mine-dialogues',source_ref='801'))
        db.add(ReturnApplication(application_no='RT-DELETE-TEST',conversation_id=801,visitor_id='owner',
            source_message_id=1,order_id='ORD002',product='智能手表',amount='599',reason='不想要了',
            conditions={'within_window':True,'unused':True,'packaging_intact':True},status='submitted'))


@pytest.mark.asyncio
async def test_delete_removes_owned_data_and_reconciles_shared_queue(deletion_client):
    client,factory,cleared=deletion_client
    await seed(factory)
    async with factory.begin() as db:
        sources = (await db.scalars(select(LowConfidenceQuestion).order_by(LowConfidenceQuestion.id))).all()
        assert await TopicClassificationRepository(db).save_batch([
            {"question_id": source.id, "labels": ["物流", "运费"]}
            for source in sources
        ]) == 4
    response=await client.delete('/api/conversations/801',params={'visitor_id':'owner'})
    assert response.status_code==200, response.text
    assert response.json()['status']=='deleted'
    assert cleared==[(801,'delete-me')]
    async with factory() as db:
        assert await db.get(Conversation,801) is None
        assert await db.get(Conversation,802) is not None
        topics = (await db.scalars(select(TopicClassification))).all()
        assert len(topics) == 1
        assert topics[0].question_id == sources[-1].id
        summary = await TopicClassificationRepository(db).summary()
        assert summary["total_questions"] == 1
        assert summary["classified_questions"] == 1
        assert summary["label_assignments"] == 2
        for model in (Message,ConversationSummary,Ticket,ToolAuditLog,LowConfidenceQuestion,ReturnApplication):
            assert await db.scalar(select(func.count()).select_from(model).where(model.conversation_id==801))==0
        assert await db.get(ReviewQueue,901) is None
        assert (await db.get(ReviewQueue,902)).occurrence_count==1
        assert (await db.get(ReviewQueue,903)).occurrence_count==0
        assert await db.get(KnowledgeChunk,900) is not None
        assert await db.scalar(select(func.count()).select_from(QaExtractionStaging))==0
        assert await db.scalar(select(func.count()).select_from(KnowledgeJobCheckpoint))==0
    assert (await client.get('/api/conversations/801/messages',params={'visitor_id':'owner'})).status_code==404


@pytest.mark.asyncio
async def test_delete_checks_owner_and_rolls_back_on_state_cleanup_failure(deletion_client,monkeypatch):
    from app.api import routes
    client,factory,cleared=deletion_client
    await seed(factory)
    assert (await client.delete('/api/conversations/801',params={'visitor_id':'another'})).status_code==403
    assert (await client.delete('/api/conversations/801',params={'visitor_id':'   '})).status_code==422
    assert (await client.delete('/api/conversations/999',params={'visitor_id':'owner'})).status_code==404
    assert not cleared
    async def fail(*args):
        raise RuntimeError('checkpoint store unavailable')
    monkeypatch.setattr(routes.chat_service,'delete_conversation_state',fail)
    response=await client.delete('/api/conversations/801',params={'visitor_id':'owner'})
    assert response.status_code==503
    async with factory() as db:
        assert await db.get(Conversation,801) is not None
        assert await db.get(ReviewQueue,901) is not None
        assert await db.scalar(select(func.count()).select_from(Message).where(Message.conversation_id==801))==1


@pytest.mark.asyncio
async def test_delete_refuses_an_active_conversation_without_touching_records(deletion_client):
    from app.services.conversation_lifecycle import conversation_operation
    client,factory,cleared=deletion_client
    await seed(factory)
    async with conversation_operation('delete-me'):
        response=await client.delete('/api/conversations/801',params={'visitor_id':'owner'})
        assert response.status_code==409
    assert not cleared
    async with factory() as db:
        assert await db.get(Conversation,801) is not None


@pytest.mark.asyncio
async def test_delete_clears_actual_checkpoint_and_memory_only_for_target_thread(tmp_path):
    from typing import TypedDict
    from types import SimpleNamespace
    from langgraph.graph import StateGraph, START, END
    from app.workflow.checkpointer import create_checkpointer
    from app.services.chat_service import ChatService
    from app.services.summary_service import SummaryService
    from app.services.history_manager import MessageHistoryManager
    class State(TypedDict):
        content: str
    saver=await create_checkpointer(str(tmp_path/'deletion-checkpoints.db'))
    try:
        graph=StateGraph(State)
        graph.add_node('echo',lambda state:state)
        graph.add_edge(START,'echo'); graph.add_edge('echo',END)
        compiled=graph.compile(checkpointer=saver)
        for thread in ('delete-me','keep-me'):
            await compiled.ainvoke({'content':'保存的历史'}, {'configurable':{'thread_id':thread}})
        config={'configurable':{'thread_id':'delete-me'}}
        assert await saver.aget_tuple(config) is not None
        service=ChatService.__new__(ChatService)
        service._checkpointer=saver
        service.summary_service=SummaryService(model=SimpleNamespace())
        service.history_manager=MessageHistoryManager()
        for thread in ('delete-me','keep-me'):
            service.history_manager.get_session_history(thread).add_user_message('记忆')
        await service.delete_conversation_state(801,'delete-me')
        assert await saver.aget_tuple(config) is None
        assert [checkpoint async for checkpoint in saver.alist(config)]==[]
        assert await saver.aget_tuple({'configurable':{'thread_id':'keep-me'}}) is not None
        assert 'delete-me' not in service.history_manager.store
        assert 'keep-me' in service.history_manager.store
    finally:
        await saver.aclose()
