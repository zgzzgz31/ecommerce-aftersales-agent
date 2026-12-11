"""测试结构化提取服务（集成测试）"""
import pytest
from app.services.extraction_service import ExtractionService


pytestmark = pytest.mark.external


# 标注样例
TEST_CASES = [
    {
        "input": "订单123456的耳机左边没声音，要换货，急用！电话13800138000",
        "expected": {
            "order_number": "123456",
            "product_info": "耳机",
            "issue_type": "换货申请",
            "urgency_level": "高",
            "sentiment": "负面",
            "contact_info": "13800138000"
        }
    },
    {
        "input": "咨询一下这款手机支持5G吗",
        "expected": {
            "issue_type": "产品咨询",
            "urgency_level": "低",
            "sentiment": "中性"
        }
    },
    {
        "input": "物流显示已签收但我没收到，订单号202401010001，要投诉快递",
        "expected": {
            "order_number": "202401010001",
            "issue_type": "服务投诉",
            "urgency_level": "中",
            "sentiment": "负面"
        }
    }
]


@pytest.mark.asyncio
async def test_extraction_case_1():
    """测试换货场景"""
    service = ExtractionService()
    result = await service.extract(TEST_CASES[0]["input"])

    expected = TEST_CASES[0]["expected"]
    assert result.order_number == expected["order_number"]
    assert result.product_info == expected["product_info"]
    assert result.issue_type == expected["issue_type"]
    assert result.urgency_level == expected["urgency_level"]
    assert result.sentiment == expected["sentiment"]
    assert result.contact_info == expected["contact_info"]


@pytest.mark.asyncio
async def test_extraction_case_2():
    """测试咨询场景"""
    service = ExtractionService()
    result = await service.extract(TEST_CASES[1]["input"])

    expected = TEST_CASES[1]["expected"]
    assert result.issue_type == expected["issue_type"]
    assert result.urgency_level == expected["urgency_level"]
    assert result.sentiment == expected["sentiment"]


@pytest.mark.asyncio
async def test_extraction_case_3():
    """测试投诉场景"""
    service = ExtractionService()
    result = await service.extract(TEST_CASES[2]["input"])

    expected = TEST_CASES[2]["expected"]
    assert result.order_number == expected["order_number"]
    assert result.issue_type == expected["issue_type"]
    assert result.urgency_level == expected["urgency_level"]
    assert result.sentiment == expected["sentiment"]
