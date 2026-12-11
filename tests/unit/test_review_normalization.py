import pytest


class FixedChain:
    def __init__(self, result):
        self.result = result
        self.inputs = None

    async def ainvoke(self, inputs):
        self.inputs = inputs
        return self.result


@pytest.mark.asyncio
async def test_normalization_accepts_localized_provider_field_names():
    from app.knowledge.review_normalization import (
        NormalizedReviewQuestion,
        ReviewNormalizationService,
    )

    service = ReviewNormalizationService(
        chain=FixedChain({
            "规范问题": "商品如何申请退货？",
            "示例答案": "请按退货政策提交申请。",
            "重复候选ID": None,
        })
    )
    result = await service.normalize("东西不合适怎么退？", [])
    assert result == NormalizedReviewQuestion(
        normalized_question="商品如何申请退货？",
        suggested_answer="请按退货政策提交申请。",
        duplicate_candidate_id=None,
    )


@pytest.mark.asyncio
async def test_normalization_returns_validated_canonical_question_and_answer():
    from app.knowledge.review_normalization import (
        NormalizedReviewQuestion,
        ReviewNormalizationService,
    )

    service = ReviewNormalizationService(
        chain=FixedChain({
            "normalized_question": "退货退款需要满足什么条件？",
            "suggested_answer": "商品符合退货条件时，可按流程申请退款。",
            "duplicate_candidate_id": None,
        })
    )
    result = await service.normalize("不想要了还能退吗？", [])
    assert result == NormalizedReviewQuestion(
        normalized_question="退货退款需要满足什么条件？",
        suggested_answer="商品符合退货条件时，可按流程申请退款。",
        duplicate_candidate_id=None,
    )


@pytest.mark.asyncio
async def test_normalization_rejects_duplicate_id_outside_supplied_candidates():
    from app.knowledge.review_normalization import ReviewNormalizationService

    service = ReviewNormalizationService(
        chain=FixedChain({
            "normalized_question": "商品如何退货？",
            "suggested_answer": "请按售后流程申请。",
            "duplicate_candidate_id": 999,
        })
    )
    with pytest.raises(ValueError, match="candidate"):
        await service.normalize(
            "东西不合适怎么退？",
            [{"id": 17, "normalized_question": "商品退货政策是什么？"}],
        )


@pytest.mark.asyncio
async def test_normalization_rejects_blank_values_after_stripping_and_unknown_fields():
    from app.knowledge.review_normalization import ReviewNormalizationService

    service = ReviewNormalizationService(
        chain=FixedChain({
            "normalized_question": "   ",
            "suggested_answer": "答案",
            "duplicate_candidate_id": None,
        })
    )
    with pytest.raises(ValueError):
        await service.normalize("问题", [])


@pytest.mark.asyncio
async def test_normalization_uses_private_safe_questions_but_never_retrieved_or_candidate_answers():
    from app.knowledge.review_normalization import ReviewNormalizationService

    chain = FixedChain({
        "normalized_question": "我的订单怎么退货？",
        "suggested_answer": "请按售后流程申请。",
        "duplicate_candidate_id": None,
    })
    service = ReviewNormalizationService(chain=chain)
    await service.normalize(
        "订单号: ABCDEF123456，手机号 13800138000 的订单如何退货？",
        evidence=[{"phone": "13800138000", "answer": "联系 user@example.com"}],
        candidates=[{"id": 1, "normalized_question": "订单 ABCDEF123456 的退款流程", "ai_suggested_answer": "candidate-secret-answer"}],
    )
    model_input = str(chain.inputs)
    for private_value in ("ABCDEF123456", "13800138000", "user@example.com"):
        assert private_value not in model_input
    assert "[PHONE]" in model_input
    assert "evidence_json" not in chain.inputs
    assert "candidate-secret-answer" not in model_input
    assert "ai_suggested_answer" not in model_input
    assert '"id": 1' in chain.inputs['candidates_json']
