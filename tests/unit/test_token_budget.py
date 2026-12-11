import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.services.token_budget import ContextBudgetCalculator, TokenEstimator


def test_acceptance_budget_arithmetic_is_deterministic():
    result = ContextBudgetCalculator(
        model_context_window=18000,
        max_output_tokens=2000,
        context_safety_margin=300,
        summary_layer1_ratio=0.7,
    ).calculate(
        system_tokens=2500,
        current_user_tokens=2000,
        evidence_tokens=3000,
        summary_tokens=1000,
        react_peak_tokens=1550,
    )

    assert (result.history_tokens, result.layer1_tokens, result.layer2_tokens) == (
        5650,
        3954,
        1695,
    )
    assert result.fits_one_turn is True


def test_too_small_budget_is_reported_without_truncating_input():
    result = ContextBudgetCalculator(model_context_window=100).calculate(
        system_tokens=50,
        current_user_tokens=60,
        evidence_tokens=0,
        summary_tokens=0,
        react_peak_tokens=0,
    )
    assert result.fits_one_turn is False
    assert result.history_tokens == 0
    assert "current user" in result.reason.lower()


def test_estimator_handles_ascii_cjk_json_and_message_roles():
    estimator = TokenEstimator(ascii_chars_per_token=4.0, cjk_chars_per_token=1.0)
    assert estimator.estimate_text("abcd") == 1
    assert estimator.estimate_text("你好") == 2
    assert estimator.estimate_text(json.dumps({"answer": "你好"}, ensure_ascii=False)) > 2
    messages = [SystemMessage("rules"), HumanMessage("你好"), AIMessage("ok"), ToolMessage("done", tool_call_id="1")]
    assert estimator.estimate_messages(messages) >= sum(estimator.estimate_text(m.content) for m in messages)
    assert estimator.name == "calibrated-fallback"
    assert estimator.calibration["ascii_chars_per_token"] == 4.0


def test_json_calibration_is_used_for_json_payloads():
    payload = json.dumps({"answer": "hello"}, ensure_ascii=False)
    conservative = TokenEstimator(ascii_chars_per_token=4.0, json_chars_per_token=2.0)
    compact = TokenEstimator(ascii_chars_per_token=4.0, json_chars_per_token=8.0)
    assert conservative.estimate_text(payload) > compact.estimate_text(payload)


def test_custom_estimator_only_needs_public_estimation_methods():
    class Adapter:
        def estimate_text(self, text):
            return len(text)

        def estimate_messages(self, messages):
            return len(messages)

    result = ContextBudgetCalculator(estimator=Adapter()).calculate(
        system_tokens=1,
        current_user_tokens=1,
        evidence_tokens=1,
        summary_tokens=1,
        react_peak_tokens=1,
    )
    assert result.estimator_name == "Adapter"
    assert result.calibration is None
