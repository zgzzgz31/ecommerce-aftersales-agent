import os
import pytest
import pytest_asyncio
from types import SimpleNamespace
from fastapi import FastAPI
from httpx import AsyncClient, ASGITransport
from sqlalchemy import select,func
from sqlalchemy.ext.asyncio import create_async_engine,async_sessionmaker
from sqlalchemy.pool import StaticPool

from app.database import Base,get_db
from app.models.db_models import Conversation,Message,Ticket,ToolAuditLog


@pytest_asyncio.fixture
async def client_fixture(monkeypatch):
    from app.api import routes
    engine=create_async_engine('sqlite+aiosqlite:///:memory:',poolclass=StaticPool)
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    factory=async_sessionmaker(engine,expire_on_commit=False)
    async def dependency():
        async with factory() as db:
            try:
                yield db
                await db.commit()
            except BaseException:
                await db.rollback();raise
    async def context(session):
        return {'selected_order_id':'ORD002','route':'refund','confidence_features':{'confident':True}}
    monkeypatch.setattr(routes.chat_service,'return_application_context',context,raising=False)
    async with factory.begin() as db:
        db.add(Conversation(id=701,session_id='return-test',user_id='owner'))
        await db.flush()
        db.add(Message(id=702,conversation_id=701,role='user',content='七天内，没用，帮我退货'))
        db.add(Message(id=703,conversation_id=701,role='assistant',content='请确认申请',source_user_message_id=702))
    app=FastAPI();app.include_router(routes.router);app.dependency_overrides[get_db]=dependency
    async with AsyncClient(transport=ASGITransport(app=app),base_url='http://test') as client:
        yield client,factory
    await engine.dispose()


def request(**changes):
    return {'session_id':'return-test','visitor_id':'owner','source_message_id':703,
            'order_id':'ORD002','reason':'不想要了','within_window':True,'unused':True,
            'packaging_intact':True,'confirmed':True,**changes}


@pytest.mark.asyncio
async def test_confirmed_return_is_persisted_once_and_receipt_survives_reload(client_fixture):
    from app.models.db_models import ReturnApplication
    client,factory=client_fixture
    a=await client.post('/api/chat/return-applications',json=request())
    async with factory() as db:
        first_audit=await db.scalar(select(ToolAuditLog).where(ToolAuditLog.tool_name=='submit_return_application'))
        diagnostic=first_audit.error_message if first_audit else 'no audit'
    assert a.status_code==200,(a.text,diagnostic)
    b=await client.post('/api/chat/return-applications',json=request())
    assert b.status_code==200,b.text
    assert a.json()['application_no']==b.json()['application_no']
    assert a.json()['status']=='submitted'
    assert '已提交' in a.json()['message'] and '退货已完成' not in a.json()['message']
    async with factory() as db:
        assert await db.scalar(select(func.count()).select_from(ReturnApplication))==1
        assert await db.scalar(select(func.count()).select_from(Ticket))==0
        receipt=await db.get(Message,a.json()['assistant_message_id'])
        assert a.json()['application_no'] in receipt.content
        audit=await db.scalar(select(ToolAuditLog).where(ToolAuditLog.tool_name=='submit_return_application'))
        assert audit.status=='成功' and audit.retry_count==0
    history=(await client.get('/api/conversations/701/messages',params={'visitor_id':'owner'})).json()
    assert any(a.json()['application_no'] in m['content'] for m in history['messages'])


@pytest.mark.asyncio
async def test_valid_ticket_and_return_survive_topic_runtime_outage(client_fixture):
    from app.models.db_models import ReturnApplication
    from app.topics.client import TopicClient, TopicServiceError

    client, factory = client_fixture
    outage_url = os.environ.get('CH10_OUTAGE_RUNTIME_URL', 'http://127.0.0.1:1')
    with pytest.raises(TopicServiceError):
        await TopicClient(outage_url, timeout_seconds=1).health()

    ticket = await client.post('/api/chat/actions/create-ticket', json={
        'session_id': 'return-test', 'description': 'marked fixture issue',
        'ticket_type': 'complaint',
    })
    assert ticket.status_code == 200, ticket.text
    assert ticket.json()['status'] == 'created'
    assert ticket.json()['ticket_no']

    returned = await client.post('/api/chat/return-applications', json=request())
    assert returned.status_code == 200, returned.text
    assert returned.json()['status'] == 'submitted'
    assert returned.json()['application_no']
    async with factory() as db:
        assert await db.scalar(select(func.count()).select_from(Ticket)) == 1
        assert await db.scalar(select(func.count()).select_from(ReturnApplication)) == 1
        assert await db.scalar(select(func.count()).select_from(ToolAuditLog).where(
            ToolAuditLog.status == '成功')) == 2


@pytest.mark.asyncio
async def test_no_write_without_valid_confirmation_ownership_and_order(client_fixture):
    client,factory=client_fixture
    for payload,expected in [(request(confirmed=False),422),(request(visitor_id='other'),403),
        (request(confirmed=1),422),
        (request(order_id='ORD001'),409),(request(reason='胡编原因'),422),
        (request(unused=False),422),(request(source_message_id=702),409)]:
        r=await client.post('/api/chat/return-applications',json=payload)
        assert r.status_code==expected,r.text
    from app.models.db_models import ReturnApplication
    async with factory() as db:
        assert await db.scalar(select(func.count()).select_from(ReturnApplication))==0


@pytest.mark.asyncio
async def test_saved_return_progress_is_owner_scoped_and_order_query_agrees(client_fixture):
    from app.services.return_application_service import overlay_return_progress
    client,factory=client_fixture
    saved=(await client.post('/api/chat/return-applications',json=request())).json()
    async with factory.begin() as db:
        db.add(Conversation(id=710,session_id='other-owner',user_id='other'))
    async with factory() as db:
        progress=await overlay_return_progress(db,701,'query_return_progress',{'order_id':'ORD002'},'random old progress')
        order=await overlay_return_progress(db,701,'query_order',{'order_id':'ORD002'},'{"order_id":"ORD002","status":"已签收"}')
        other=await overlay_return_progress(db,710,'query_return_progress',{'order_id':'ORD002'},'random old progress')
        assert progress['application_no']==order['application_no']==saved['application_no']
        assert progress['return_status']==order['return_status']=='已提交，待审核'
        assert order['status']=='已签收'
        assert other['return_status']=='未提交'


@pytest.mark.asyncio
async def test_new_return_tool_is_denied_without_frontend_confirmation(client_fixture):
    from app.services.tool_executor import ToolExecutor
    from app.tools.setup import setup_tools
    from app.tools.registry import tool_registry
    from app.models.db_models import ReturnApplication
    _,factory=client_fixture
    setup_tools()
    async with factory.begin() as db:
        result=await ToolExecutor(db,tool_registry).execute_tool_call({'name':'submit_return_application',
            'id':'model-write','args':{k:v for k,v in request().items() if k in {'order_id','reason','source_message_id','within_window','unused','packaging_intact'}}},701)
        assert result.additional_kwargs['tool_execution']['status']=='权限拒绝'
        assert await db.scalar(select(func.count()).select_from(ReturnApplication))==0


@pytest.mark.asyncio
async def test_saved_progress_reads_db_when_both_llm_and_remote_tool_are_offline(client_fixture,monkeypatch):
    from contextvars import ContextVar
    from langchain_core.messages import HumanMessage
    from app.services import chat_service as module
    from app.tools.registry import ToolRegistry
    from app.tools.spec import ToolSpec
    client,factory=client_fixture
    response=await client.post('/api/chat/return-applications',json=request())
    response.raise_for_status()
    class OfflineTool:
        async def ainvoke(self,*args):raise AssertionError('Remote MCP must not run')
    class OfflineModel:
        def bind_tools(self,*args):raise AssertionError('Model must not run')
    registry=ToolRegistry()
    registry.register(ToolSpec('query_return_progress','progress',{'type':'object','properties':{'order_id':{'type':'string'}},'required':['order_id']},'mcp','after_sales','read',OfflineTool()))
    monkeypatch.setattr(module,'tool_registry',registry)
    events=[];monkeypatch.setattr(module,'get_stream_writer',lambda:events.append)
    service=module.ChatService.__new__(module.ChatService)
    service._request_context=ContextVar('progress-offline-test')
    async with factory() as db:
        service._request_context.set(SimpleNamespace(db=db))
        result=await service._run_agent(state={'conversation_id':701,'selected_order_id':'ORD002',
            'raw_message':'这笔订单的退货申请进度到哪了？','messages':[HumanMessage(content='查进度')]},model=OfflineModel())
        assert response.json()['application_no'] in result.answer
        assert result.tokens==0
        assert '待审核' in result.answer
        audit=await db.scalar(select(ToolAuditLog).where(ToolAuditLog.tool_name=='query_return_progress'))
        assert audit.status=='成功'
