"""Pure metrics and threshold selection for ch04 evaluation."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from app.evaluation.schemas import (
    CalibrationCandidate,
    CalibrationCase,
    CalibrationResult,
    MetricSummary,
    StrategyAggregate,
    StrategyCaseResult,
)


def recall_at(
    retrieved: Sequence[int], relevant: set[int] | frozenset[int], k: int
) -> float | None:
    if not relevant:
        return None
    hits = relevant.intersection(retrieved[:k])
    return len(hits) / len(relevant)


def mrr_at(
    retrieved: Sequence[int], relevant: set[int] | frozenset[int], k: int = 10
) -> float | None:
    if not relevant:
        return None
    for rank, chunk_id in enumerate(retrieved[:k], start=1):
        if chunk_id in relevant:
            return 1.0 / rank
    return 0.0


def _mean(values: Iterable[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def calibration_evidence(
    results: Sequence[CalibrationCase], min_answerable_recall: float = 0.90
) -> CalibrationResult:
    observed = sorted(
        {
            score
            for case in results
            for score in (
                case.observed_scores
                or (() if case.top_score is None else (case.top_score,))
            )
        }
    )
    if not observed:
        raise ValueError("calibration requires at least one observed score")

    answerable = [
        case for case in results if case.answerable and case.relevant_chunk_ids
    ]
    unknown = [case for case in results if not case.answerable]
    if not answerable:
        raise ValueError("calibration requires answerable cases")
    if not unknown:
        raise ValueError("calibration requires unknown cases")

    candidates: list[CalibrationCandidate] = []
    for threshold in observed:
        recalls = []
        for case in answerable:
            retained = (
                case.retrieved_chunk_ids
                if case.top_score is not None and case.top_score >= threshold
                else ()
            )
            recalls.append(
                recall_at(retained, case.relevant_chunk_ids, k=10) or 0.0
            )
        answerable_recall = sum(recalls) / len(recalls)
        unknown_rejection_rate = sum(
            case.top_score is None or case.top_score < threshold
            for case in unknown
        ) / len(unknown)
        candidates.append(
            CalibrationCandidate(
                threshold=threshold,
                answerable_recall=answerable_recall,
                unknown_rejection_rate=unknown_rejection_rate,
                eligible=answerable_recall >= min_answerable_recall,
            )
        )

    eligible = [candidate for candidate in candidates if candidate.eligible]
    if not eligible:
        raise ValueError("no observed threshold preserves answerable recall")
    selected = min(
        eligible,
        key=lambda candidate: (
            -candidate.unknown_rejection_rate,
            candidate.threshold,
        ),
    )
    return CalibrationResult(
        threshold=selected.threshold,
        min_answerable_recall=min_answerable_recall,
        candidates=tuple(candidates),
    )


def calibrate_threshold(
    results: Sequence[CalibrationCase], min_answerable_recall: float = 0.90
) -> float:
    return calibration_evidence(results, min_answerable_recall).threshold


def _summarize(results: Sequence[StrategyCaseResult]) -> MetricSummary:
    answerable = [result for result in results if result.answerable]
    unknown = [result for result in results if not result.answerable]
    retrieval = [result for result in results if result.relevant_chunk_ids]

    def retrieval_metric(metric):
        return _mean(
            metric(result.retrieved_chunk_ids, result.relevant_chunk_ids)
            for result in retrieval
        )

    scored_faithfulness = [
        result.faithfulness.faithful
        and not (result.answerable and result.refused)
        for result in results
    ]
    return MetricSummary(
        case_count=len(results),
        retrieval_case_count=len(retrieval),
        answerable_case_count=len(answerable),
        unknown_case_count=len(unknown),
        recall_at_1=retrieval_metric(lambda got, want: recall_at(got, want, 1)),
        recall_at_5=retrieval_metric(lambda got, want: recall_at(got, want, 5)),
        recall_at_10=retrieval_metric(lambda got, want: recall_at(got, want, 10)),
        mrr_at_10=retrieval_metric(lambda got, want: mrr_at(got, want, 10)),
        answer_coverage=(
            sum(not result.refused for result in answerable) / len(answerable)
            if answerable
            else None
        ),
        unknown_refusal_rate=(
            sum(result.refused for result in unknown) / len(unknown)
            if unknown
            else None
        ),
        faithfulness=(
            sum(scored_faithfulness) / len(scored_faithfulness)
            if scored_faithfulness
            else None
        ),
    )


def aggregate_strategy_results(
    results: Sequence[StrategyCaseResult],
) -> StrategyAggregate:
    buckets = sorted({result.bucket for result in results})
    difficulties = sorted({result.difficulty for result in results})
    return StrategyAggregate(
        overall=_summarize(results),
        buckets={
            bucket: _summarize(
                [result for result in results if result.bucket == bucket]
            )
            for bucket in buckets
        },
        difficulties={
            difficulty: _summarize(
                [result for result in results if result.difficulty == difficulty]
            )
            for difficulty in difficulties
        },
    )
