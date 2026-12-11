"""Pure-Python multilabel evaluation with explicit zero_division=0.

Macro-F1 averages all taxonomy labels, including labels with zero support.
Such labels remain in per_label but are excluded from evaluated_labels;
their zero scores are not evidence that the class was actually evaluated.
Empty inputs yield zero aggregate metrics and sample_count=0.
"""

from collections import Counter
import math

from app.topics.taxonomy import Taxonomy, decode_logits


def _validate_matrix(matrix: list[list[int]], width: int) -> None:
    if not isinstance(matrix, list):
        raise ValueError("Binary matrix must be a list of rows")
    for row in matrix:
        if not isinstance(row, list) or len(row) != width:
            raise ValueError("Binary matrix row width must match taxonomy")
        if any(not isinstance(value, (int, float)) or not math.isfinite(value)
               or value not in (0, 1) for value in row):
            raise ValueError("Matrix values must be binary 0 or 1")


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.


def multilabel_metrics(truth: list[list[int]], predicted: list[list[int]],
                       taxonomy: Taxonomy) -> dict:
    """Count every label's TP/FP/FN/TN; never treat this as multiclass."""
    _validate_matrix(truth, len(taxonomy.labels))
    _validate_matrix(predicted, len(taxonomy.labels))
    if len(truth) != len(predicted):
        raise ValueError("Truth and predictions must have matching sample counts")
    per_label = {}
    total_tp = total_fp = total_fn = 0
    for index, label in enumerate(taxonomy.labels):
        tp = fp = fn = tn = 0
        for actual, guessed in zip(truth, predicted):
            a, p = actual[index], guessed[index]
            if a and p:
                tp += 1
            elif p:
                fp += 1
            elif a:
                fn += 1
            else:
                tn += 1
        per_label[label] = {
            "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn),
            "f1": _ratio(2 * tp, 2 * tp + fp + fn), "support": tp + fn,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        }
        total_tp += tp
        total_fp += fp
        total_fn += fn
    return {
        "sample_count": len(truth), "zero_division": 0, "per_label": per_label,
        "evaluated_labels": [label for label, row in per_label.items() if row["support"] > 0],
        "micro_f1": _ratio(2 * total_tp, 2 * total_tp + total_fp + total_fn),
        "macro_f1": sum(row["f1"] for row in per_label.values()) / len(taxonomy.labels),
        "subset_accuracy": _ratio(sum(a == p for a, p in zip(truth, predicted)), len(truth)),
        "predicted_label_count_distribution": dict(sorted(Counter(int(sum(row)) for row in predicted).items())),
    }


def select_threshold(val_logits: list[list[float]], val_labels: list[list[int]],
                     taxonomy: Taxonomy) -> dict:
    """Choose one threshold using validation macro-F1 only."""
    _validate_matrix(val_labels, len(taxonomy.labels))
    if not val_labels or len(val_logits) != len(val_labels):
        raise ValueError("A complete nonempty validation set is required")
    candidates = []
    for step in range(25, 76, 5):
        threshold = step / 100
        decoded, fallback_count = decode_logits(val_logits, threshold, taxonomy)
        predicted = [[int(label in row) for label in taxonomy.labels] for row in decoded]
        metrics = multilabel_metrics(val_labels, predicted, taxonomy)
        candidates.append({"threshold": threshold, "macro_f1": metrics["macro_f1"],
                           "micro_f1": metrics["micro_f1"],
                           "subset_accuracy": metrics["subset_accuracy"],
                           "fallback_count": fallback_count})
    selected = max(candidates, key=lambda row: (row["macro_f1"],
                        -abs(row["threshold"] - 0.5), row["threshold"]))
    return {"threshold": selected["threshold"], "selection_metric": "macro_f1",
            "tie_break": "nearest_0.5_then_higher", "selected": selected,
            "baseline_0_5": next(row for row in candidates if row["threshold"] == 0.5),
            "candidates": candidates}
