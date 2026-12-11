import json
import logging

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from app.services.context_observability import (
    configure_context_file_logging,
    log_context,
    validate_startup_budget,
)
from app.services.token_budget import TokenEstimator


def test_context_log_contains_exact_projection_shape_and_boundaries(caplog):
    messages = [SystemMessage(content="规则"), HumanMessage(content="我要查订单")]
    with caplog.at_level(logging.INFO, logger="app.services.context_observability"):
        payload = log_context(
            "model_ctx", messages, TokenEstimator(), conversation_id=7,
            summary_upto_msg_id=3, layer1_from_msg_id=8,
        )
    assert payload["message_count"] == 2
    assert payload["summary_upto_msg_id"] == 3
    assert payload["layer1_from_msg_id"] == 8
    record = next(r.message for r in caplog.records if r.message.startswith("model_ctx "))
    data = json.loads(record.split(" ", 1)[1])
    assert data["messages"][1]["content"] == "我要查订单"


def test_context_log_redacts_keys_and_tool_payloads(caplog):
    messages = [
        HumanMessage(content="api_key=sk-1234567890abcdef token=secret-value"),
        ToolMessage(content='{"password":"hunter2","order":"1001"}', tool_call_id="x", name="query_order"),
    ]
    with caplog.at_level(logging.INFO, logger="app.services.context_observability"):
        log_context("history_ctx", messages, TokenEstimator())
    line = "\n".join(r.message for r in caplog.records)
    assert "sk-1234567890abcdef" not in line
    assert "secret-value" not in line
    assert "hunter2" not in line
    assert "REDACTED_TOOL_RESULT" in line


def test_utf8_rotating_handler_writes_app_log(tmp_path):
    path = tmp_path / "log" / "app.log"
    root = logging.getLogger("context-log-test")
    handler = configure_context_file_logging(path)
    try:
        root.addHandler(handler)
        root.setLevel(logging.INFO)
        root.info("history_ctx 测试")
        handler.flush()
        assert "history_ctx 测试" in path.read_text(encoding="utf-8")
    finally:
        root.removeHandler(handler)


def test_startup_budget_validation_reports_fit_and_failure(caplog):
    good = validate_startup_budget(
        model_context_window=18000, max_output_tokens=2000,
        context_safety_margin=300, system_tokens=2500,
        current_user_tokens=2000, evidence_tokens=3000,
        summary_tokens=1000, react_peak_tokens=1550,
    )
    assert (good.history_tokens, good.layer1_tokens, good.layer2_tokens) == (5650, 3954, 1695)
    with caplog.at_level(logging.ERROR, logger="app.services.context_observability"):
        bad = validate_startup_budget(
            model_context_window=100, max_output_tokens=20,
            context_safety_margin=10, system_tokens=80,
            current_user_tokens=20, raise_on_error=False,
        )
    assert bad.fits_one_turn is False
    assert "context_budget_validation status=error" in caplog.text

