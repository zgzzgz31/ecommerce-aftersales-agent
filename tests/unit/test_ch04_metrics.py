"""Behavior tests for ch04 retrieval, calibration, and aggregate metrics."""

import pytest

from app.evaluation.metrics import (
    aggregate_strategy_results,
    calibrate_threshold,
    calibration_evidence,
    mrr_at,
    recall_at,
)
from app.evaluation.schemas import CalibrationCase, StrategyCaseResult


def test_recall_and_mrr_use_all_relevant_chunks():
    retrieved = [9, 2, 7, 4]
    relevant = {2, 4}

    assert recall_at(retrieved, relevant, 1) == 0.0
    assert recall_at(retrieved, relevant, 2) == 0.5
    assert recall_at(retrieved, relevant, 10) == 1.0
    assert mrr_at(retrieved, relevant, 10) == 0.5


def test_empty_relevant_set_has_no_retrieval_metric_value():
    assert recall_at([1, 2], set(), 10) is None
    assert mrr_at([1, 2], set(), 10) is None


def _calibration_cases() -> list[CalibrationCase]:
    cases = [
        CalibrationCase(
            case_id=f"A{index:02d}",
            answerable=True,
            top_score=score,
            retrieved_chunk_ids=(index,),
            relevant_chunk_ids=frozenset({index}),
        )
        for index, score in enumerate(
            [0.95, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60, 0.55, 0.50],
            start=1,
        )
    ]
    cases.extend(
        [
            CalibrationCase(
                case_id="D01",
                answerable=False,
                top_score=0.61,
                retrieved_chunk_ids=(101,),
                relevant_chunk_ids=frozenset(),
            ),
            CalibrationCase(
                case_id="D02",
                answerable=False,
                top_score=0.52,
                retrieved_chunk_ids=(102,),
                relevant_chunk_ids=frozenset(),
            ),
        ]
    )
    return cases


def test_calibration_preserves_ninety_percent_answerable_recall():
    result = calibration_evidence(_calibration_cases(), min_answerable_recall=0.90)

    assert calibrate_threshold(_calibration_cases(), 0.90) == 0.55
    assert result.threshold == 0.55
    selected = next(
        candidate for candidate in result.candidates
        if candidate.threshold == result.threshold
    )
    assert selected.answerable_recall == pytest.approx(0.90)
    assert selected.unknown_rejection_rate == pytest.approx(0.50)
    rejected = next(
        candidate for candidate in result.candidates
        if candidate.threshold == 0.60
    )
    assert rejected.eligible is False


def test_calibration_breaks_equal_rejection_ties_toward_lower_observed_score():
    cases = [
        CalibrationCase(
            case_id="A01",
            answerable=True,
            top_score=0.8,
            retrieved_chunk_ids=(1,),
            relevant_chunk_ids=frozenset({1}),
        ),
        CalibrationCase(
            case_id="A02",
            answerable=True,
            top_score=0.7,
            retrieved_chunk_ids=(2,),
            relevant_chunk_ids=frozenset({2}),
        ),
        CalibrationCase(
            case_id="D01",
            answerable=False,
            top_score=0.4,
            retrieved_chunk_ids=(3,),
            relevant_chunk_ids=frozenset(),
        ),
    ]

    assert calibrate_threshold(cases, min_answerable_recall=0.5) == 0.7


def test_calibration_candidates_include_every_observed_rerank_score():
    cases = [
        CalibrationCase(
            case_id="A01",
            answerable=True,
            top_score=0.9,
            observed_scores=(0.9, 0.55),
            retrieved_chunk_ids=(1, 2),
            relevant_chunk_ids=frozenset({1}),
        ),
        CalibrationCase(
            case_id="D01",
            answerable=False,
            top_score=0.4,
            observed_scores=(0.4, 0.3),
            retrieved_chunk_ids=(3, 4),
            relevant_chunk_ids=frozenset(),
        ),
    ]

    evidence = calibration_evidence(cases, min_answerable_recall=1.0)

    assert [candidate.threshold for candidate in evidence.candidates] == [
        0.3, 0.4, 0.55, 0.9
    ]
    assert evidence.threshold == 0.55


def _result(
    case_id: str,
    bucket: str,
    difficulty: str,
    *,
    answerable: bool,
    relevant: frozenset[int],
    retrieved: tuple[int, ...],
    refused: bool,
    faithful: bool,
) -> StrategyCaseResult:
    return StrategyCaseResult(
        case_id=case_id,
        bucket=bucket,
        difficulty=difficulty,
        strategy="dense",
        answerable=answerable,
        relevant_chunk_ids=relevant,
        retrieved_chunk_ids=retrieved,
        retrieved_scores=tuple(0.9 - index / 10 for index in range(len(retrieved))),
        answer="refusal" if refused else "answer",
        refused=refused,
        faithfulness={"faithful": faithful, "reason": "literal fixture"},
        evidence=(),
    )


def test_aggregation_produces_overall_bucket_and_difficulty_metrics():
    results = [
        _result(
            "A01", "A_policy", "easy", answerable=True,
            relevant=frozenset({1, 2}), retrieved=(1, 9, 2),
            refused=False, faithful=True,
        ),
        _result(
            "A02", "A_policy", "hard", answerable=True,
            relevant=frozenset({3}), retrieved=(9,),
            refused=True, faithful=True,
        ),
        _result(
            "D01", "D_unknown", "hard", answerable=False,
            relevant=frozenset(), retrieved=(8,),
            refused=True, faithful=True,
        ),
    ]

    aggregate = aggregate_strategy_results(results)

    assert aggregate.overall.case_count == 3
    assert aggregate.overall.retrieval_case_count == 2
    assert aggregate.overall.recall_at_1 == pytest.approx(0.25)
    assert aggregate.overall.recall_at_5 == pytest.approx(0.50)
    assert aggregate.overall.recall_at_10 == pytest.approx(0.50)
    assert aggregate.overall.mrr_at_10 == pytest.approx(0.50)
    assert aggregate.overall.answer_coverage == pytest.approx(0.50)
    assert aggregate.overall.unknown_refusal_rate == pytest.approx(1.0)
    # The answerable refusal is deliberately scored unfaithful even if the
    # raw judge outcome is true, so omission cannot improve this metric.
    assert aggregate.overall.faithfulness == pytest.approx(2 / 3)
    assert aggregate.buckets["A_policy"].case_count == 2
    assert aggregate.buckets["D_unknown"].recall_at_10 is None
    assert aggregate.difficulties["easy"].answer_coverage == pytest.approx(1.0)
    assert aggregate.difficulties["hard"].unknown_refusal_rate == pytest.approx(1.0)
