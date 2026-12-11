"""Hand-calculated multilabel counts; no training framework required."""

import importlib

import pytest


def calculate(truth, predicted):
    taxonomy = importlib.import_module("app.topics.taxonomy").load_taxonomy()
    return importlib.import_module("topic_training.metrics").multilabel_metrics(truth, predicted, taxonomy)


def test_hand_calculated_two_label_matrix_reports_all_classes():
    # A: TP=1 FP=1 FN=1 TN=1; B: TP=1 FP=0 FN=1 TN=2.
    truth = [[1, 1] + [0] * 15, [1, 0] + [0] * 15,
             [0, 1] + [0] * 15, [0] * 17]
    predicted = [[1, 1] + [0] * 15, [0] * 17,
                 [1, 0] + [0] * 15, [0] * 17]
    report = calculate(truth, predicted)
    assert len(report["per_label"]) == 17
    assert report["per_label"]["退换货"] == dict(
        precision=.5, recall=.5, f1=.5, support=2, tp=1, fp=1, fn=1, tn=1)
    assert report["per_label"]["物流"] == dict(
        precision=1., recall=.5, f1=pytest.approx(2/3), support=2, tp=1, fp=0, fn=1, tn=2)
    assert report["per_label"]["其他"] == dict(
        precision=0., recall=0., f1=0., support=0, tp=0, fp=0, fn=0, tn=4)
    assert report["micro_f1"] == pytest.approx(4 / 7)
    assert report["macro_f1"] == pytest.approx((.5 + 2 / 3) / 17)
    assert report["subset_accuracy"] == .5
    assert report["zero_division"] == 0
    assert report["evaluated_labels"] == ["退换货", "物流"]
    assert report["predicted_label_count_distribution"] == {0: 2, 1: 1, 2: 1}


def test_binary_matrix_counts_and_zero_division_are_explicit():
    report = calculate([[1] + [0] * 16, [0] * 17], [[1] + [0] * 16, [1] + [0] * 16])
    row = report["per_label"]["退换货"]
    assert (row["tp"], row["fp"], row["fn"], row["tn"]) == (1, 1, 0, 0)
    assert row["precision"] == .5 and row["recall"] == 1


def test_empty_evaluation_is_explicitly_unevaluated():
    report = calculate([], [])
    assert report["sample_count"] == 0
    assert report["evaluated_labels"] == []
    assert report["micro_f1"] == report["macro_f1"] == report["subset_accuracy"] == 0


@pytest.mark.parametrize("truth,predicted", [
    ([[0] * 17], []), ([[0] * 16], [[0] * 17]),
    ([[0] * 17], [[0] * 18]), ([[2] + [0] * 16], [[0] * 17]),
    ([[float("nan")] + [0] * 16], [[0] * 17]),
    ([[0] * 17], [[.5] + [0] * 16]), ([[0] * 17], [["1"] + [0] * 16]),
])
def test_metrics_reject_misaligned_or_nonbinary_matrices(truth, predicted):
    with pytest.raises(ValueError):
        calculate(truth, predicted)
