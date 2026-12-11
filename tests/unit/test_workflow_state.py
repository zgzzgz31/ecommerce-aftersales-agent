import os

os.environ.setdefault("OPENAI_API_BASE", "https://example.test/v1")
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("MODEL_NAME", "test-model")
os.environ.setdefault("DATABASE_URL", "sqlite+aiosqlite:///test.db")

from app.config import Settings
from langchain_core.messages import HumanMessage
from langgraph.graph.message import add_messages
from app.workflow.state import AgentLimits, create_initial_state


def test_workflow_settings_have_required_defaults_without_changing_existing_defaults():
    settings = Settings(
        _env_file=None,
        openai_api_base="https://example.test/v1",
        openai_api_key="test-key",
        model_name="test-model",
        database_url="sqlite+aiosqlite:///test.db",
    )

    assert settings.workflow_checkpoint_path == ".data/workflow-checkpoints.db"
    assert settings.workflow_max_agent_steps == 4
    assert settings.workflow_max_agent_tokens == 6000
    assert settings.workflow_intent_model_temperature == 0.0
    assert settings.max_tokens == 2048
    assert settings.temperature == 0.7


def test_answer_temperature_defaults_to_deterministic_zero():
    settings = Settings(
        _env_file=None,
        openai_api_base="https://example.test/v1",
        openai_api_key="test-key",
        model_name="test-model",
        database_url="sqlite+aiosqlite:///test.db",
    )

    assert settings.answer_temperature == 0.0


def test_initial_workflow_state_has_safe_defaults_and_agent_limits():
    state = create_initial_state(
        session_id="session-1",
        conversation_id=42,
        raw_message="Where is my order?",
    )

    assert state["session_id"] == "session-1"
    assert state["conversation_id"] == 42
    assert state["raw_message"] == "Where is my order?"
    assert state["resolved_message"] == "Where is my order?"
    assert state["messages"] == []
    assert state["history_context_messages"] == []
    assert state["model_context_messages"] == []
    assert state["intent"] is None
    assert state["route"] is None
    assert state["response_text"] is None
    assert state["terminal_reason"] is None
    assert state["agent_steps"] == 0
    assert state["agent_tokens"] == 0
    assert state["max_agent_steps"] == AgentLimits().max_steps == 4
    assert state["max_agent_tokens"] == AgentLimits().max_tokens == 6000


def test_initial_workflow_state_copies_custom_agent_limits():
    state = create_initial_state(
        session_id="session-2",
        conversation_id=43,
        raw_message="Track my order",
        agent_limits=AgentLimits(max_steps=2, max_tokens=123),
    )

    assert state["max_agent_steps"] == 2
    assert state["max_agent_tokens"] == 123


def test_initial_state_has_formal_router_defaults():
    state = create_initial_state(
        session_id="s",
        conversation_id=1,
        raw_message="这个能退吗",
    )

    assert state["rewritten_query"] == "这个能退吗"
    assert state["understanding_needs_context"] is False
    assert state["intent_confidence"] is None
    assert state["pending_slot"] is None
    assert state["selected_order_id"] is None
    assert state["expanded_queries"] == []
    assert state["order_context"] is None
    assert state["pending_business_message"] is None


def test_add_messages_replays_a_db_message_id_without_duplication():
    first = HumanMessage(content="first", id="db-message-41")
    second = HumanMessage(content="second", id="db-message-42")

    merged = add_messages([first], [second])
    replayed = add_messages(merged, [first])

    assert [message.id for message in merged] == ["db-message-41", "db-message-42"]
    assert [message.id for message in replayed] == ["db-message-41", "db-message-42"]
