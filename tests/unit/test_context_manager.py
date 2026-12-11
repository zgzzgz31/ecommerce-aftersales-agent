from dataclasses import dataclass

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.services.context_manager import ContextManager
from app.services.context_types import (
    ContextBoundaries,
    ContextLimits,
    ContextMessage,
)


@dataclass
class Summary:
    content: str


def _context_message(message_id, role, content, turn=0, tool_name=None):
    return ContextMessage(
        id=message_id,
        role=role,
        content=content,
        turn_index=turn,
        tool_name=tool_name,
    )


def test_anchor_partitioning_and_source_objects_are_unchanged():
    manager = ContextManager()
    original = [
        _context_message(1, "user", "old user", turn=1),
        _context_message(2, "assistant", "old answer", turn=1),
        _context_message(3, "user", "middle user", turn=2),
        _context_message(4, "assistant", "middle answer" * 3, turn=2),
        _context_message(5, "tool", "private result", turn=2, tool_name="lookup"),
        _context_message(6, "user", "recent user", turn=3),
        _context_message(7, "assistant", "recent answer", turn=3),
    ]
    before = [(item.id, item.role, item.content, item.tool_name, item.turn_index) for item in original]

    projection = manager.build_projection(
        system_message=SystemMessage(content="stable system"),
        messages=original,
        summaries=[Summary("old summary")],
        current_user="now",
        evidence_text="evidence",
        boundaries=ContextBoundaries(summary_upto_msg_id=2, layer1_from_msg_id=5),
        limits=ContextLimits(history_tokens=500, layer1_tokens=100, layer2_tokens=400),
    )

    # id <= summary anchor is absent; layer 2 contains 3..5; layer 1 is 6..7.
    assert [message.content for message in projection.model_ctx[1:4]] == [
        "middle user",
        ("middle answer" * 3)[: manager.ASSISTANT_PREFIX_CHARS],
        "[工具结果已执行：lookup]",
    ]
    assert [message.content for message in projection.model_ctx[4:6]] == [
        "recent user",
        "recent answer",
    ]
    assert isinstance(projection.model_ctx[0], SystemMessage)
    assert projection.model_ctx[-2].content == "now"
    assert "old summary" in projection.model_ctx[-1].content
    assert "evidence" in projection.model_ctx[-1].content
    assert before == [(item.id, item.role, item.content, item.tool_name, item.turn_index) for item in original]


def test_half_compression_preserves_user_and_limits_assistant_and_tool():
    manager = ContextManager()
    user = _context_message(1, "user", "用户原话必须逐字保留。")
    assistant_text = "回答" * 100
    assistant = _context_message(2, "assistant", assistant_text)
    tool = _context_message(3, "tool", "large payload should not appear", tool_name="find_order")

    assert manager.render_half_compressed(user).content == user.content
    assert manager.render_half_compressed(assistant).content == assistant_text[:80]
    rendered_tool = manager.render_half_compressed(tool)
    assert isinstance(rendered_tool, ToolMessage)
    assert rendered_tool.content == "[工具结果已执行：find_order]"
    assert "large payload" not in rendered_tool.content


def test_layer1_excludes_oldest_incomplete_pair_and_keeps_newest_complete_pair():
    manager = ContextManager()
    source = [
        _context_message(10, "assistant", "orphan old answer", turn=1),
        _context_message(11, "user", "newest question", turn=2),
        _context_message(12, "assistant", "newest answer", turn=2),
    ]
    projection = manager.build_projection(
        system_message=SystemMessage(content="rules"),
        messages=source,
        summaries=[],
        current_user="current",
        evidence_text="",
        boundaries=ContextBoundaries(layer1_from_msg_id=9),
        limits=ContextLimits(history_tokens=500, layer1_tokens=100, layer2_tokens=100),
    )

    assert [message.content for message in projection.model_ctx[1:-1]] == [
        "newest question",
        "newest answer",
    ]


def test_missing_legacy_anchors_put_uncaptured_history_in_layer1():
    projection = ContextManager().build_projection(
        system_message=SystemMessage(content="rules"),
        messages=[
            _context_message(1, "user", "old", turn=1),
            _context_message(2, "assistant", "answer", turn=1),
        ],
        summaries=[],
        current_user="current",
        evidence_text="",
        boundaries=ContextBoundaries(),
        limits=ContextLimits(history_tokens=100, layer1_tokens=100, layer2_tokens=0),
    )
    assert [message.content for message in projection.model_ctx[1:-1]] == ["old", "answer"]


def test_model_order_and_history_projection_do_not_include_tools_or_evidence():
    manager = ContextManager()
    source = [
        _context_message(1, "user", "prior question", turn=1),
        _context_message(2, "tool", "tool payload", turn=1, tool_name="lookup"),
        _context_message(3, "assistant", "prior answer", turn=1),
    ]
    projection = manager.build_projection(
        system_message=SystemMessage(content="persona and tool definitions"),
        messages=source,
        summaries=[Summary("compressed facts")],
        current_user="current question",
        evidence_text="retrieved policy",
        boundaries=ContextBoundaries(layer1_from_msg_id=0),
        limits=ContextLimits(history_tokens=1000, layer1_tokens=1000, layer2_tokens=0),
    )

    assert isinstance(projection.model_ctx[0], SystemMessage)
    assert [type(message) for message in projection.model_ctx[1:4]] == [
        HumanMessage,
        ToolMessage,
        AIMessage,
    ]
    assert projection.model_ctx[4].content == "current question"
    assert "compressed facts" in projection.model_ctx[5].content
    assert "retrieved policy" in projection.model_ctx[5].content
    assert all(not isinstance(message, ToolMessage) for message in projection.history_ctx)
    assert all("retrieved policy" not in str(message.content) for message in projection.history_ctx)
    assert "compressed facts" in projection.history_ctx[0].content

