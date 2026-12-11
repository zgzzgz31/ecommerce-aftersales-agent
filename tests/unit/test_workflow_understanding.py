import pytest
from langchain_core.messages import AIMessage, HumanMessage

from app.workflow.understanding import UnderstandingService


class FakeModel:
    def __init__(self, content):
        self.content = content
        self.calls = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        return AIMessage(content=self.content)


@pytest.mark.asyncio
async def test_complete_question_skips_model_and_preserves_text():
    model = FakeModel('{"resolved_message":"bad","rewritten_query":"bad","needs_context":true}')
    result = await UnderstandingService(model).understand("退款规则是什么？", [])
    assert result.resolved_message == "退款规则是什么？"
    assert result.rewritten_query == "退款规则是什么？"
    assert result.needs_context is False
    assert model.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("message", ["它怎么退？", "这个能退吗？", "那个订单呢？", "上面说的怎么申请？", "刚才那个怎么处理？"])
async def test_reference_markers_call_model(message):
    model = FakeModel('{"resolved_message":"退款规则","rewritten_query":"退款规则","needs_context":true}')
    result = await UnderstandingService(model).understand(message, [HumanMessage(content="退款政策"), AIMessage(content="支持退款")])
    assert result.resolved_message == "退款规则"
    assert model.calls


@pytest.mark.asyncio
async def test_no_history_falls_back_without_inventing_context():
    model = FakeModel('{"resolved_message":"x","rewritten_query":"y","needs_context":true}')
    result = await UnderstandingService(model).understand("它怎么退？", [])
    assert result.resolved_message == "它怎么退？"
    assert result.rewritten_query == "它怎么退？"
    assert result.needs_context is False
    assert model.calls == []


@pytest.mark.asyncio
async def test_no_history_fallback_normalizes_original_text():
    result = await UnderstandingService(FakeModel("{}")).understand("  它   怎么退？  ", [])
    assert result == result.__class__("它 怎么退？", "它 怎么退？", False)


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [
    '{"resolved_message":"退款规则","rewritten_query":"退款规则","needs_context":true}',
    '```json\n{"resolved_message":"退款规则","rewritten_query":"退款规则","needs_context":true}\n```',
])
async def test_parses_exact_object_and_optional_fence(content):
    model = FakeModel(content)
    result = await UnderstandingService(model).understand("这个怎么退？", [HumanMessage(content="退款政策")])
    assert result.rewritten_query == "退款规则"
    assert result.needs_context is True


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [
    '{"resolved_message":"a","rewritten_query":"b","needs_context":true,"extra":"x"}',
    '{"resolved_message":"a","resolved_message":"b","rewritten_query":"b","needs_context":true}',
    '{"resolved_message":"","rewritten_query":"b","needs_context":true}',
    '{"resolved_message":"a","rewritten_query":"b","needs_context":"true"}',
    'not json',
])
async def test_malformed_model_output_falls_back(content):
    model = FakeModel(content)
    result = await UnderstandingService(model).understand("这个怎么退？", [HumanMessage(content="退款政策")])
    assert result.resolved_message == "这个怎么退？"
    assert result.rewritten_query == "这个怎么退？"
    assert result.needs_context is False


@pytest.mark.asyncio
async def test_parse_failure_fallback_normalizes_original_text():
    result = await UnderstandingService(FakeModel("not json")).understand(
        "  这个   怎么退？  ", [HumanMessage(content="退款政策")]
    )
    assert result.resolved_message == "这个 怎么退？"
    assert result.rewritten_query == "这个 怎么退？"
    assert result.needs_context is False


@pytest.mark.asyncio
async def test_history_is_limited_to_last_ten_human_or_ai_messages():
    model = FakeModel('{"resolved_message":"a","rewritten_query":"b","needs_context":true}')
    history = [HumanMessage(content=str(i)) for i in range(12)]
    await UnderstandingService(model).understand("这个怎么退？", history)
    sent = model.calls[0]
    assert len(sent) == 2
    assert [m.content for m in sent[1:]] == ["这个怎么退？"]
    assert "2" in sent[0].content and "11" in sent[0].content
