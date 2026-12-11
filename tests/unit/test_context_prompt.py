from langchain_core.messages import HumanMessage, SystemMessage

from app.services.context_manager import ContextManager
from app.services.context_types import ContextBoundaries, ContextLimits


def test_summary_and_evidence_share_one_user_projection_after_current_question():
    projection = ContextManager().build_projection(
        system_message=SystemMessage(content="stable instructions"),
        messages=[],
        summaries=["summary one", "summary two"],
        current_user="current question",
        evidence_text="retrieval evidence",
        boundaries=ContextBoundaries(),
        limits=ContextLimits(history_tokens=100, layer1_tokens=70, layer2_tokens=30),
    )

    assert isinstance(projection.model_ctx[0], SystemMessage)
    assert isinstance(projection.model_ctx[1], HumanMessage)
    assert projection.model_ctx[1].content == "current question"
    assert isinstance(projection.model_ctx[2], HumanMessage)
    assert "summary one\nsummary two" in projection.model_ctx[2].content
    assert "retrieval evidence" in projection.model_ctx[2].content
    assert len(projection.model_ctx) == 3
