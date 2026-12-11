import json

import pytest
from langchain_core.messages import AIMessage

from app.knowledge.generation_control import (
    KNOWLEDGE_REFUSAL,
    KNOWLEDGE_UNAVAILABLE,
    KnowledgeGenerationController,
    place_evidence_for_prompt,
)
from app.prompts.knowledge_self_check_prompt import get_knowledge_self_check_system_prompt
from app.knowledge.schemas import KnowledgeEvidence, KnowledgeToolResult


def make_evidence(count: int) -> list[KnowledgeEvidence]:
    return [
        KnowledgeEvidence(
            citation=index,
            chunk_id=100 + index,
            score=1.0 - index / 100,
            section_path=f"政策 > 第{index}节",
            content_type="policy",
            question=f"问题{index}",
            answer=f"答案{index}",
        )
        for index in range(1, count + 1)
    ]


class RecordingRepository:
    def __init__(self):
        self.saved: list[dict] = []

    async def add(self, conversation_id, raw_question, source, reason, retrieved_chunks=None):
        self.saved.append(
            {
                "conversation_id": conversation_id,
                "raw_question": raw_question,
                "source": source,
                "reason": reason,
                "retrieved_chunks": retrieved_chunks,
            }
        )


class FailingRepository:
    async def add(self, conversation_id, raw_question, source, reason, retrieved_chunks=None):
        raise RuntimeError("database write failed with sensitive parameters")


class FixedModel:
    def __init__(self, content: str):
        self.content = content
        self.calls: list[list] = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        return AIMessage(content=self.content)


def result_json(status: str, *, evidence=None, reason=None) -> str:
    return KnowledgeToolResult(
        status=status,
        canonical_query="标准问法",
        reason=reason,
        evidence=evidence or [],
    ).model_dump_json()


def test_prompt_placement_puts_rank_one_first_and_rank_two_last():
    ordered = place_evidence_for_prompt(make_evidence(10))
    assert [item.citation for item in ordered] == [1, 3, 5, 7, 9, 10, 8, 6, 4, 2]


def test_self_check_matches_evidence_to_the_scope_of_the_question():
    prompt = get_knowledge_self_check_system_prompt()
    assert "按用户实际询问范围判断" in prompt
    assert "通用政策、流程或通常时效" in prompt
    assert "不得因缺少某笔订单的实时状态而拒答" in prompt


@pytest.mark.asyncio
async def test_retrieval_low_confidence_refuses_and_persists_original_question():
    repository = RecordingRepository()
    controller = KnowledgeGenerationController(FixedModel('{"useful": true, "reason": "ok"}'), repository)

    decision = await controller.decide(
        raw_question="邮费到底咋算呀",
        conversation_id=7,
        knowledge_results=[result_json("low_confidence", reason="no_candidates")],
    )

    assert decision.kind == "refuse"
    assert decision.response == KNOWLEDGE_REFUSAL
    assert repository.saved == [
        {
            "conversation_id": 7,
            "raw_question": "邮费到底咋算呀",
            "source": "retrieval_low_conf",
            "reason": "no_candidates",
            "retrieved_chunks": None,
        }
    ]


@pytest.mark.asyncio
async def test_self_check_false_refuses_and_persists_original_question():
    repository = RecordingRepository()
    controller = KnowledgeGenerationController(
        FixedModel('{"useful": false, "reason": "证据没有到账日期"}'), repository
    )

    decision = await controller.decide(
        raw_question="这款到底能不能当天到账？",
        conversation_id=8,
        knowledge_results=[result_json("ok", evidence=make_evidence(2))],
    )

    assert decision.kind == "refuse"
    assert decision.response == KNOWLEDGE_REFUSAL
    assert repository.saved[0]["source"] == "self_check"
    assert repository.saved[0]["raw_question"] == "这款到底能不能当天到账？"
    assert repository.saved[0]["reason"] == "证据没有到账日期"


@pytest.mark.asyncio
async def test_self_check_parse_failure_refuses_without_persistence():
    repository = RecordingRepository()
    controller = KnowledgeGenerationController(FixedModel("not-json"), repository)

    decision = await controller.decide(
        raw_question="邮费多少",
        conversation_id=9,
        knowledge_results=[result_json("ok", evidence=make_evidence(2))],
    )

    assert decision.kind == "refuse"
    assert decision.response == KNOWLEDGE_REFUSAL
    assert decision.reason == "self_check_invalid_response"
    assert repository.saved == []


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_useful", ["yes", 1])
async def test_self_check_rejects_coerced_boolean_values(invalid_useful):
    repository = RecordingRepository()
    content = json.dumps({"useful": invalid_useful, "reason": "not strict"})
    controller = KnowledgeGenerationController(FixedModel(content), repository)

    decision = await controller.decide(
        raw_question="邮费多少",
        conversation_id=9,
        knowledge_results=[result_json("ok", evidence=make_evidence(2))],
    )

    assert decision.kind == "refuse"
    assert decision.reason == "self_check_invalid_response"
    assert repository.saved == []


@pytest.mark.asyncio
async def test_low_confidence_write_failure_does_not_change_refusal(caplog):
    controller = KnowledgeGenerationController(
        FixedModel('{"useful": true, "reason": "ok"}'), FailingRepository()
    )

    decision = await controller.decide(
        raw_question="不要出现在日志里的原话",
        conversation_id=9,
        knowledge_results=[result_json("low_confidence", reason="no_candidates")],
    )

    assert decision.kind == "refuse"
    assert decision.response == KNOWLEDGE_REFUSAL
    assert "low_confidence_persist_failed source=retrieval_low_conf" in caplog.text
    assert "不要出现在日志里的原话" not in caplog.text
    assert "sensitive parameters" not in caplog.text


@pytest.mark.asyncio
async def test_runtime_outage_is_not_saved_as_low_confidence():
    repository = RecordingRepository()
    model = FixedModel('{"useful": true, "reason": "ok"}')
    controller = KnowledgeGenerationController(model, repository)

    decision = await controller.decide(
        raw_question="邮费多少",
        conversation_id=10,
        knowledge_results=[result_json("unavailable", reason="knowledge_runtime_unavailable")],
    )

    assert decision.kind == "unavailable"
    assert decision.response == KNOWLEDGE_UNAVAILABLE
    assert repository.saved == []
    assert model.calls == []


@pytest.mark.asyncio
async def test_useful_evidence_is_returned_and_prompt_uses_edge_placement():
    repository = RecordingRepository()
    model = FixedModel(json.dumps({"useful": True, "reason": "证据充分"}, ensure_ascii=False))
    evidence = make_evidence(10)
    controller = KnowledgeGenerationController(model, repository)

    decision = await controller.decide(
        raw_question="退货规则是什么",
        conversation_id=11,
        knowledge_results=[result_json("ok", evidence=evidence)],
    )

    assert decision.kind == "answer"
    assert [item.citation for item in decision.evidence] == list(range(1, 11))
    prompt_payload = model.calls[0][-1].content
    positions = [prompt_payload.index(f"[{citation}]") for citation in [1, 3, 5, 7, 9, 10, 8, 6, 4, 2]]
    assert positions == sorted(positions)
    assert repository.saved == []


@pytest.mark.asyncio
async def test_multiple_knowledge_results_are_deduplicated_and_capped_at_ten():
    repository = RecordingRepository()
    model = FixedModel('{"useful": true, "reason": "证据充分"}')
    first = make_evidence(7)
    second = [
        item.model_copy(update={"chunk_id": item.chunk_id + 100})
        for item in make_evidence(7)
    ]
    controller = KnowledgeGenerationController(model, repository)

    decision = await controller.decide(
        raw_question="组合问题",
        conversation_id=12,
        knowledge_results=[
            result_json("ok", evidence=first),
            result_json("ok", evidence=second),
        ],
    )

    assert decision.kind == "answer"
    assert len(decision.evidence) == 10
    assert [item.citation for item in decision.evidence] == list(range(1, 11))
