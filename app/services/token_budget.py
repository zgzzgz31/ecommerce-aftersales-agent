"""Token estimation and context window budgeting."""
from dataclasses import dataclass
import json
import math
from typing import Any, Sequence

from langchain_core.messages import BaseMessage


class TokenEstimator:
    """A single configurable estimator with a deterministic calibrated fallback."""

    name = "calibrated-fallback"

    def __init__(self, *, ascii_chars_per_token: float = 4.0,
                 cjk_chars_per_token: float = 1.0,
                 json_chars_per_token: float = 3.0):
        self.calibration = {
            "ascii_chars_per_token": ascii_chars_per_token,
            "cjk_chars_per_token": cjk_chars_per_token,
            "json_chars_per_token": json_chars_per_token,
        }

    def estimate_text(self, text: str) -> int:
        if not text:
            return 0
        text = str(text)
        ascii_count = cjk_count = 0
        json_ascii_count = 0
        is_json = False
        try:
            # JSON syntax and quoted values have a separate calibration because
            # punctuation/escaping density differs from ordinary prose.
            parsed = json.loads(text)
            is_json = isinstance(parsed, (dict, list))
        except (TypeError, ValueError, json.JSONDecodeError):
            pass
        for char in text:
            if "\u2e80" <= char <= "\u9fff" or "\uf900" <= char <= "\ufaff":
                cjk_count += 1
            else:
                ascii_count += 1
                if is_json:
                    json_ascii_count += 1
        ascii_ratio = self.calibration["json_chars_per_token"] if is_json else self.calibration["ascii_chars_per_token"]
        return max(1, math.ceil(
            (json_ascii_count if is_json else ascii_count) / ascii_ratio
            + cjk_count / self.calibration["cjk_chars_per_token"]
        ))

    def estimate_messages(self, messages: Sequence[BaseMessage]) -> int:
        total = 0
        for message in messages:
            content: Any = getattr(message, "content", "")
            if not isinstance(content, str):
                content = str(content)
            total += self.estimate_text(content) + 4
            total += self.estimate_text(getattr(message, "type", ""))
        return total


@dataclass(frozen=True)
class ContextBudget:
    history_tokens: int
    layer1_tokens: int
    layer2_tokens: int
    fits_one_turn: bool
    reason: str
    estimator_name: str = "calibrated-fallback"
    calibration: dict[str, float] | None = None


class ContextBudgetCalculator:
    def __init__(self, *, model_context_window: int = 18000,
                 max_output_tokens: int = 2000,
                 context_safety_margin: int = 300,
                 summary_layer1_ratio: float = 0.7,
                 estimator: TokenEstimator | None = None):
        self.model_context_window = model_context_window
        self.max_output_tokens = max_output_tokens
        self.context_safety_margin = context_safety_margin
        self.summary_layer1_ratio = summary_layer1_ratio
        self.estimator = estimator or TokenEstimator()

    def calculate(self, *, system_tokens: int, current_user_tokens: int,
                  evidence_tokens: int, summary_tokens: int,
                  react_peak_tokens: int) -> ContextBudget:
        history = self.model_context_window - (
            system_tokens + current_user_tokens + evidence_tokens + summary_tokens
            + self.max_output_tokens + self.context_safety_margin + react_peak_tokens
        )
        if history < 0:
            return ContextBudget(0, 0, 0, False,
                                 "Current user input and required turn overhead exceed the model context window.",
                                 getattr(self.estimator, "name", self.estimator.__class__.__name__),
                                 getattr(self.estimator, "calibration", None))
        layer1 = math.floor(max(0, history - 1) * self.summary_layer1_ratio)
        layer2 = max(0, history - layer1 - 1)
        return ContextBudget(history, layer1, layer2, True, "Fits within the model context window.",
                             getattr(self.estimator, "name", self.estimator.__class__.__name__),
                             getattr(self.estimator, "calibration", None))
