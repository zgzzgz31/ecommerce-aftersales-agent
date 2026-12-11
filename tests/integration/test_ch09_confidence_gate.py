from types import SimpleNamespace

import pytest

from app.knowledge.schemas import KnowledgeEvidence, KnowledgeToolResult
from app.workflow.nodes import confidence_gate


class LowConfidenceRepository:
    async def add(self, **_kwargs):
        return None


@pytest.mark.asyncio
async def test_weak_evidence_refusal_emits_features_and_snapshot_before_agent(
    monkeypatch, tmp_path
):
    evidence = KnowledgeEvidence(
        citation=1,
        chunk_id=12,
        score=0.01,
        section_path="配送政策 > 运费说明",
        content_type="policy",
        question="邮费是多少",
        answer="订单满99元包邮。",
    )
    result = KnowledgeToolResult(
        status="ok",
        canonical_query="邮费",
        evidence=[evidence],
    )
    state = {
        "knowledge_result": result.model_dump(mode="json"),
        "conversation_id": 1,
        "raw_message": "邮费",
    }
    dependencies = SimpleNamespace(low_confidence_repository=LowConfidenceRepository())

    update = await confidence_gate(state, dependencies)

    features = update["confidence_features"]
    assert features["rerank_top1"] == 0.01
    assert features["effective_evidence_count"] == 1
    assert features["top1_top2_margin"] == 0.01
    assert features["confident"] is False
    assert features["reason"] == "insufficient_effective_evidence"
    assert update["evidence_snapshot"][0]["chunk_id"] == 12


@pytest.mark.asyncio
async def test_confidence_gate_refuses_when_calibrated_evidence_count_is_too_low(monkeypatch):
    import app.workflow.nodes as nodes

    evidence = [
        KnowledgeEvidence(
            citation=index,
            chunk_id=20 + index,
            score=score,
            section_path="配送政策",
            content_type="policy",
            question="邮费是多少",
            answer="订单满99元包邮。",
        )
        for index, score in enumerate((0.8, 0.7), start=1)
    ]
    state = {
        "knowledge_result": KnowledgeToolResult(
            status="ok", canonical_query="邮费", evidence=evidence
        ).model_dump(mode="json"),
        "conversation_id": 1,
        "raw_message": "邮费",
    }
    dependencies = SimpleNamespace(low_confidence_repository=LowConfidenceRepository())
    monkeypatch.setattr(nodes, "_knowledge_min_score", lambda: 0.5)
    monkeypatch.setattr(nodes, "_knowledge_min_evidence_count", lambda: 3)
    monkeypatch.setattr(nodes, "_knowledge_min_score_margin", lambda: 0.05)

    update = await confidence_gate(state, dependencies)

    assert update["terminal_reason"] == "knowledge_refused"
    assert update["confidence_reason"] == "insufficient_effective_evidence"
    assert update["confidence_features"]["effective_evidence_count"] == 2
