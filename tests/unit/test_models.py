"""测试数据模型"""
import pytest
from pydantic import ValidationError
from app.config import Settings
from app.models import ChatRequest, AfterSalesInfo


def test_online_retrieval_defaults_are_fixed():
    """Changing candidate or rerank limits silently changes online retrieval quality."""
    config = Settings(
        openai_api_base="https://example.invalid/v1",
        openai_api_key="test-key",
        model_name="test-model",
        database_url="sqlite+aiosqlite:///:memory:",
        _env_file=None,
    )

    assert config.knowledge_dense_top_k == 50
    assert config.knowledge_bm25_top_k == 50
    assert config.knowledge_rerank_top_k == 10
    # Exact observed recommendation from report-20260920T052750Z.json.
    assert config.knowledge_rerank_min_score == 0.04430599988743972


def test_chat_request_valid():
    """测试有效的聊天请求"""
    req = ChatRequest(session_id="test_123", message="你好")
    assert req.session_id == "test_123"
    assert req.message == "你好"


def test_chat_request_empty_message():
    """测试空消息应该失败"""
    with pytest.raises(ValidationError):
        ChatRequest(session_id="test_123", message="")


def test_after_sales_info_valid():
    """测试有效的售后信息"""
    info = AfterSalesInfo(
        order_number="123456",
        issue_type="退款申请",
        issue_description="商品质量问题",
        urgency_level="高",
        sentiment="负面"
    )
    assert info.order_number == "123456"
    assert info.issue_type == "退款申请"


def test_after_sales_info_invalid_issue_type():
    """测试无效的诉求类型"""
    with pytest.raises(ValidationError):
        AfterSalesInfo(
            issue_type="无效类型",
            issue_description="测试",
            urgency_level="高",
            sentiment="负面"
        )


def test_after_sales_info_empty_description():
    """测试空问题描述应该失败"""
    with pytest.raises(ValidationError):
        AfterSalesInfo(
            issue_type="退款申请",
            issue_description="",
            urgency_level="高",
            sentiment="负面"
        )
