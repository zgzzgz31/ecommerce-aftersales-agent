"""FAQ和工单工具单元测试"""
import json

import pytest
import pytest_asyncio
from datetime import datetime
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from app.models.db_models import Base, Faq, KnowledgeChunk, Ticket
from app.knowledge.query_understanding import QueryUnderstandingService
from app.knowledge.runtime_client import KnowledgeRuntimeClient
from app.knowledge.schemas import QueryUnderstanding
from app.repositories.faq_repo import FaqRepository
from app.tools.implementations import query_faq, create_ticket
from knowledge_runtime.schemas import SearchHit


# 测试数据库配置
TEST_DATABASE_URL = "sqlite+aiosqlite:///:memory:"


@pytest_asyncio.fixture
async def db_engine():
    """创建测试数据库引擎"""
    engine = create_async_engine(
        TEST_DATABASE_URL,
        echo=False,
        future=True
    )

    # 创建所有表
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    yield engine

    # 清理
    await engine.dispose()


@pytest_asyncio.fixture
async def db_session(db_engine):
    """创建测试数据库会话"""
    async_session = async_sessionmaker(
        db_engine,
        class_=AsyncSession,
        expire_on_commit=False
    )

    async with async_session() as session:
        yield session
        await session.rollback()


@pytest_asyncio.fixture(autouse=True)
async def dense_faq_search(db_session, monkeypatch):
    chunks = [
        KnowledgeChunk(
            category="faq",
            questions="\u5982\u4f55\u7533\u8bf7\u9000\u8d27\uff1f",
            answer="\u5728\u8ba2\u5355\u8be6\u60c5\u9875\u7533\u8bf7\u9000\u8d27\u3002",
            vectorize_status="done",
        ),
        KnowledgeChunk(
            category="faq",
            questions="\u7269\u6d41\u67e5\u8be2\u5728\u54ea\u91cc\uff1f",
            answer="\u8fdb\u5165\u8ba2\u5355\u5373\u53ef\u67e5\u8be2\u7269\u6d41\u3002",
            vectorize_status="done",
        ),
        KnowledgeChunk(
            category="faq",
            questions="\u5982\u4f55\u4fee\u6539\u6536\u8d27\u5730\u5740\uff1f",
            answer="\u672a\u53d1\u8d27\u524d\u53ef\u4fee\u6539\u5730\u5740\u3002",
            vectorize_status="done",
        ),
    ]
    db_session.add_all(chunks)
    await db_session.commit()

    async def fake_search(_client, request) -> list[SearchHit]:
        keywords = request.bm25_query
        top_k = request.limit
        if "xyz123" in keywords:
            return []
        if "\u7269\u6d41" in keywords:
            return [SearchHit(id=chunks[1].id, score=0.95)]
        if "\u6536\u8d27\u5730\u5740" in keywords:
            return [SearchHit(id=chunks[2].id, score=0.95)]
        return [SearchHit(id=chunk.id, score=0.95) for chunk in chunks[:top_k]]

    async def legacy_search(*_args, **_kwargs):
        raise AssertionError("legacy FAQ path used")

    async def understand(_self, raw_query, allowed):
        return QueryUnderstanding(canonical_query=raw_query)

    monkeypatch.setattr(KnowledgeRuntimeClient, "search", fake_search)
    monkeypatch.setattr(QueryUnderstandingService, "understand", understand)
    monkeypatch.setattr(FaqRepository, "search", legacy_search)


@pytest_asyncio.fixture
async def sample_faqs(db_session):
    """创建测试FAQ数据"""
    faqs_data = [
        {
            "question": "如何申请退货？",
            "answer": "在订单详情页点击退货按钮，填写退货原因即可。",
            "keywords": "退货,退款,申请"
        },
        {
            "question": "物流查询在哪里？",
            "answer": "进入我的订单，点击查看物流即可追踪包裹。",
            "keywords": "物流,快递,查询"
        },
        {
            "question": "支付失败怎么办？",
            "answer": "请检查银行卡余额，或联系银行客服。",
            "keywords": "支付,付款,失败"
        },
        {
            "question": "如何修改收货地址？",
            "answer": "订单未发货前可在订单详情修改地址。",
            "keywords": "地址,收货,修改"
        }
    ]

    for data in faqs_data:
        faq = Faq(**data)
        db_session.add(faq)

    await db_session.commit()
    return faqs_data


class TestQueryFaq:
    """FAQ查询工具测试"""

    @pytest.mark.asyncio
    async def test_query_faq_with_results(self, db_session, sample_faqs):
        """测试查询到FAQ结果"""
        result = await query_faq.ainvoke({
            "keywords": "退货",
            "db": db_session
        })

        payload = json.loads(result)
        assert payload["status"] == "ok"
        assert "如何申请退货" in result
        assert payload["evidence"]

    @pytest.mark.asyncio
    async def test_query_faq_no_results(self, db_session, sample_faqs):
        result = await query_faq.ainvoke({"keywords": "xyz123", "db": db_session})
        payload = json.loads(result)
        assert payload["status"] == "low_confidence"
        assert payload["reason"] == "no_candidates"
        return
        """测试查询不到FAQ结果"""
        result = await query_faq.ainvoke({
            "keywords": "不存在的关键词xyz123",
            "db": db_session
        })

        assert "未找到相关问题" in result
        assert "联系人工客服" in result

    @pytest.mark.asyncio
    async def test_query_faq_multiple_results(self, db_session, sample_faqs):
        result = await query_faq.ainvoke({"keywords": "query", "db": db_session})
        payload = json.loads(result)
        assert payload["status"] == "ok"
        assert len(payload["evidence"]) <= 10
        return
        """测试返回多个FAQ结果"""
        result = await query_faq.ainvoke({
            "keywords": "查询",
            "db": db_session
        })

        # 应包含多个Q&A对
        assert result.count("Q:") <= 3  # 最多3条
        payload = json.loads(result)
        assert payload["status"] == "ok"
        assert len(payload["evidence"]) <= 10

    @pytest.mark.asyncio
    async def test_query_faq_keyword_match(self, db_session, sample_faqs):
        """测试关键词匹配功能"""
        result = await query_faq.ainvoke({
            "keywords": "物流",
            "db": db_session
        })

        assert "物流查询在哪里" in result

    @pytest.mark.asyncio
    async def test_query_faq_question_match(self, db_session, sample_faqs):
        """测试问题标题匹配功能"""
        result = await query_faq.ainvoke({
            "keywords": "收货地址",
            "db": db_session
        })

        assert "修改收货地址" in result

    @pytest.mark.asyncio
    async def test_query_faq_empty_keywords(self, db_session, sample_faqs):
        result = await query_faq.ainvoke({"keywords": "", "db": db_session})
        payload = json.loads(result)
        assert payload["status"] == "low_confidence"
        assert payload["reason"] == "empty_query"
        return
        """测试空关键词"""
        result = await query_faq.ainvoke({
            "keywords": "",
            "db": db_session
        })

        # 空关键词应匹配所有FAQ（最多3条）
        assert result.count("Q:") <= 3

    @pytest.mark.asyncio
    async def test_query_faq_format(self, db_session, sample_faqs):
        result = await query_faq.ainvoke({"keywords": "returns", "db": db_session})
        payload = json.loads(result)
        assert set(payload) == {"status", "canonical_query", "reason", "evidence"}
        assert set(payload["evidence"][0]) == {
            "citation", "chunk_id", "score", "section_path", "content_type",
            "question", "answer",
        }
        return
        """测试返回格式"""
        result = await query_faq.ainvoke({
            "keywords": "退货",
            "db": db_session
        })

        # 验证格式：Q: xxx\nA: xxx
        lines = result.split("\n")
        q_lines = [line for line in lines if line.startswith("Q:")]
        a_lines = [line for line in lines if line.startswith("A:")]

        assert len(q_lines) > 0
        assert len(a_lines) > 0
        assert len(q_lines) == len(a_lines)


class TestCreateTicket:
    """工单创建工具测试"""

    @pytest.mark.asyncio
    async def test_create_ticket_success(self, db_session):
        """测试成功创建工单"""
        result = await create_ticket.ainvoke({
            "description": "商品质量问题需要退货",
            "ticket_type": "refund",
            "conversation_id": 1,
            "db": db_session
        })

        assert isinstance(result, str)
        assert "工单已创建" in result
        assert "工单号" in result
        assert "TK" in result
        assert "24小时内处理" in result

    @pytest.mark.asyncio
    async def test_create_ticket_generates_ticket_no(self, db_session):
        """测试工单号生成"""
        result = await create_ticket.ainvoke({
            "description": "账号登录异常",
            "ticket_type": "technical",
            "conversation_id": 2,
            "db": db_session
        })

        # 工单号格式：TK + YYYYMMDD + 序号
        assert "TK" in result

        # 提取工单号
        import re
        match = re.search(r'TK\d{8}\d{3}', result)
        assert match is not None

        ticket_no = match.group()
        assert len(ticket_no) == 13  # TK(2) + 日期(8) + 序号(3)

        # 验证日期部分
        date_part = ticket_no[2:10]
        today = datetime.now().strftime("%Y%m%d")
        assert date_part == today

    @pytest.mark.asyncio
    async def test_create_ticket_sequential_numbers(self, db_session):
        """测试工单号顺序递增"""
        # 创建第一个工单
        result1 = await create_ticket.ainvoke({
            "description": "问题1",
            "ticket_type": "other",
            "conversation_id": 3,
            "db": db_session
        })

        # 创建第二个工单
        result2 = await create_ticket.ainvoke({
            "description": "问题2",
            "ticket_type": "other",
            "conversation_id": 4,
            "db": db_session
        })

        # 提取工单号
        import re
        ticket_no1 = re.search(r'TK\d{8}\d{3}', result1).group()
        ticket_no2 = re.search(r'TK\d{8}\d{3}', result2).group()

        # 序号应该递增
        seq1 = int(ticket_no1[-3:])
        seq2 = int(ticket_no2[-3:])
        assert seq2 == seq1 + 1

    @pytest.mark.asyncio
    async def test_create_ticket_persists_to_database(self, db_session):
        """测试工单保存到数据库"""
        description = "商品损坏需要赔偿"
        ticket_type = "complaint"
        conversation_id = 5

        result = await create_ticket.ainvoke({
            "description": description,
            "ticket_type": ticket_type,
            "conversation_id": conversation_id,
            "db": db_session
        })

        # 提取工单号
        import re
        ticket_no = re.search(r'TK\d{8}\d{3}', result).group()

        # 从数据库验证
        from sqlalchemy import select
        stmt = select(Ticket).where(Ticket.ticket_no == ticket_no)
        db_result = await db_session.execute(stmt)
        ticket = db_result.scalar_one_or_none()

        assert ticket is not None
        assert ticket.ticket_no == ticket_no
        assert ticket.description == description
        assert ticket.ticket_type == ticket_type
        assert ticket.conversation_id == conversation_id
        assert ticket.status == "pending"

    @pytest.mark.asyncio
    async def test_create_ticket_different_types(self, db_session):
        """测试不同类型工单"""
        ticket_types = ["refund", "complaint", "technical", "other"]

        for ticket_type in ticket_types:
            result = await create_ticket.ainvoke({
                "description": f"测试{ticket_type}类型工单",
                "ticket_type": ticket_type,
                "conversation_id": 6,
                "db": db_session
            })

            assert "工单已创建" in result
            assert "TK" in result

    @pytest.mark.asyncio
    async def test_create_ticket_with_long_description(self, db_session):
        """测试长描述工单"""
        long_description = "这是一个很长的问题描述。" * 50

        result = await create_ticket.ainvoke({
            "description": long_description,
            "ticket_type": "other",
            "conversation_id": 7,
            "db": db_session
        })

        assert "工单已创建" in result

        # 验证保存到数据库
        import re
        ticket_no = re.search(r'TK\d{8}\d{3}', result).group()

        from sqlalchemy import select
        stmt = select(Ticket).where(Ticket.ticket_no == ticket_no)
        db_result = await db_session.execute(stmt)
        ticket = db_result.scalar_one_or_none()

        assert ticket.description == long_description
