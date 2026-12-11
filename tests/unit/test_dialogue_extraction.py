"""Structured DeepSeek dialogue extraction behavior."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.knowledge.dialogue_extraction import (
    DialogueKnowledgeExtractor,
    ExtractionConfigurationError,
)
from app.knowledge.schemas import (
    DialogueTranscript,
    DialogueTurn,
    ExtractedQa,
    ExtractionBatch,
)
from scripts.evaluate_knowledge import build_transcript


def transcript(source_ref="conversation-1"):
    return DialogueTranscript(
        source_ref=source_ref,
        turns=[
            DialogueTurn(
                user_message_ids=[1],
                assistant_message_id=2,
                question="订单号A20260916001，电话13800138000，邮费是多少？",
                answer="订单满99元包邮，否则运费8元。",
            )
        ],
        last_assistant_id=2,
    )


@pytest.mark.asyncio
async def test_extract_sends_only_redacted_dialogue_content_to_chain():
    """Moving redaction after the model call would disclose original PII to the provider."""
    extractor = DialogueKnowledgeExtractor.__new__(DialogueKnowledgeExtractor)
    extractor.chain = SimpleNamespace(
        ainvoke=AsyncMock(return_value=ExtractionBatch(items=[]))
    )

    await extractor.extract([transcript()])

    payload = json.loads(extractor.chain.ainvoke.await_args.args[0]["dialogues_json"])
    serialized = json.dumps(payload, ensure_ascii=False)
    assert "A20260916001" not in serialized
    assert "13800138000" not in serialized
    assert "[ORDER_ID]" in serialized
    assert "[PHONE]" in serialized


@pytest.mark.asyncio
async def test_extract_rejects_unknown_sources_and_output_pii():
    """Trusting model source references or output text could misroute rows or persist PII."""
    extractor = DialogueKnowledgeExtractor.__new__(DialogueKnowledgeExtractor)
    extractor.chain = SimpleNamespace(
        ainvoke=AsyncMock(
            return_value=ExtractionBatch(
                items=[
                    ExtractedQa(
                        source_ref="conversation-1",
                        category="配送服务",
                        question="邮费是多少？",
                        answer="订单满99元包邮，否则运费8元。",
                    ),
                    ExtractedQa(
                        source_ref="unknown",
                        category="配送服务",
                        question="什么时候发货？",
                        answer="48小时内。",
                    ),
                    ExtractedQa(
                        source_ref="conversation-1",
                        category="配送服务",
                        question="如何联系？",
                        answer="拨打13800138000。",
                    ),
                    ExtractedQa(
                        source_ref="conversation-1",
                        category="配送服务",
                        question="送到哪里？",
                        answer="送到上海市浦东新区世纪大道东方明珠附近。",
                    ),
                ]
            )
        )
    )

    result = await extractor.extract([transcript()])

    assert result == [
        ExtractedQa(
            source_ref="conversation-1",
            category="配送服务",
            question="邮费是多少？",
            answer="订单满99元包邮，否则运费8元。",
        )
    ]


def test_extractor_refuses_any_model_other_than_fixed_deepseek(monkeypatch):
    """A changed environment model must fail instead of silently changing extraction behavior."""
    from app.knowledge import dialogue_extraction

    monkeypatch.setattr(dialogue_extraction.settings, "extraction_model", "other-model")

    with pytest.raises(ExtractionConfigurationError, match="deepseek-flash"):
        DialogueKnowledgeExtractor()


@pytest.mark.parametrize(
    ("model_name", "base_url"),
    [
        ("other-model", "https://api.deepseek.com"),
        ("deepseek-flash", "https://other.example/v1"),
    ],
)
def test_extractor_rejects_injected_model_with_alternate_identity(
    model_name, base_url
):
    """Injection for tests must not bypass the fixed model and endpoint contract."""
    class FakeModel:
        def __init__(self):
            self.model_name = model_name
            self.base_url = base_url

        def with_structured_output(self, *args, **kwargs):
            return self

    with pytest.raises(ExtractionConfigurationError, match="deepseek-flash"):
        DialogueKnowledgeExtractor(model=FakeModel())


def test_evaluation_transcript_pairs_around_tool_messages_without_exposing_them():
    """Including tool messages in evaluation would fail to test the production privacy boundary."""
    record = {
        "id": "tool-case",
        "messages": [
            {"role": "user", "content": "第一句"},
            {"role": "user", "content": "第二句"},
            {"role": "tool", "content": "SECRET-TOOL-TRACE"},
            {"role": "assistant", "content": "公开回答"},
        ],
    }

    built = build_transcript(record)

    assert built.source_ref == "tool-case"
    assert built.last_assistant_id == 4
    assert built.turns[0].user_message_ids == [1, 2]
    assert built.turns[0].assistant_message_id == 4
    assert built.turns[0].question == "第一句\n第二句"
    assert "SECRET-TOOL-TRACE" not in built.model_dump_json()
