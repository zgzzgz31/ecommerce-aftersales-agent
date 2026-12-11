"""Threshold calibration for reranked ch04 evidence observations."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
import hashlib
import json
import math


class CalibrationError(ValueError):
    """The supplied labeled observations cannot support a safe threshold."""


@dataclass(frozen=True)
class CalibrationCase:
    case_id: str
    answerable: bool
    rerank_top1: float | None = None
    retrieved_chunk_ids: tuple[int, ...] = ()
    relevant_chunk_ids: frozenset[int] = frozenset()
    rerank_scores: tuple[float, ...] = ()

    @property
    def scores(self) -> tuple[float, ...]:
        if self.rerank_scores:
            return self.rerank_scores
        return () if self.rerank_top1 is None else (self.rerank_top1,)

    @property
    def top1(self) -> float | None:
        scores = self.scores
        return scores[0] if scores else None

    @property
    def margin(self) -> float | None:
        scores = self.scores
        if not scores:
            return None
        return scores[0] - scores[1] if len(scores) > 1 else scores[0]


@dataclass(frozen=True)
class ThresholdCandidate:
    threshold: float
    min_effective_evidence_count: int
    margin_minimum: float
    answerable_recall: float
    unknown_refusal_rate: float
    eligible: bool


@dataclass(frozen=True)
class CalibrationResult:
    dataset_sha256: str
    case_count: int
    answerable_case_count: int
    unknown_case_count: int
    min_answerable_recall: float
    eligible_thresholds: tuple[ThresholdCandidate, ...]
    candidates: tuple[ThresholdCandidate, ...]
    selected_threshold: float
    selected_min_effective_evidence_count: int
    selected_margin_minimum: float
    answerable_recall: float
    unknown_refusal_rate: float


def _dataset_digest(cases: Sequence[CalibrationCase]) -> str:
    serialized = [
        {
            "case_id": case.case_id,
            "answerable": case.answerable,
            "rerank_scores": list(case.scores),
            "retrieved_chunk_ids": list(case.retrieved_chunk_ids),
            "relevant_chunk_ids": sorted(case.relevant_chunk_ids),
        }
        for case in cases
    ]
    raw = json.dumps(serialized, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _accepted(
    case: CalibrationCase,
    threshold: float,
    min_effective_evidence_count: int,
    margin_minimum: float,
) -> bool:
    scores = case.scores
    if not scores or scores[0] < threshold:
        return False
    effective_count = sum(score >= threshold for score in scores)
    margin = scores[0] - scores[1] if len(scores) > 1 else scores[0]
    return effective_count >= min_effective_evidence_count and margin >= margin_minimum


def _case_recall(
    case: CalibrationCase,
    threshold: float,
    min_effective_evidence_count: int,
    margin_minimum: float,
) -> float:
    if not _accepted(case, threshold, min_effective_evidence_count, margin_minimum):
        return 0.0
    if not case.relevant_chunk_ids:
        return 0.0
    hits = case.relevant_chunk_ids.intersection(case.retrieved_chunk_ids[:10])
    return len(hits) / len(case.relevant_chunk_ids)


def calibrate_thresholds(
    cases: Sequence[CalibrationCase],
    candidate_grid: Iterable[float],
    min_answerable_recall: float = 0.90,
    *,
    dataset_sha256: str | None = None,
) -> CalibrationResult:
    cases = tuple(cases)
    thresholds = sorted({float(value) for value in candidate_grid})
    answerable = [case for case in cases if case.answerable]
    unknown = [case for case in cases if not case.answerable]
    if not cases or not answerable or not unknown:
        raise CalibrationError("calibration requires answerable and unknown cases")
    if not thresholds or any(not math.isfinite(value) for value in thresholds):
        raise CalibrationError("calibration requires finite candidate thresholds")
    if not math.isfinite(min_answerable_recall) or not 0 <= min_answerable_recall <= 1:
        raise CalibrationError("minimum answerable recall must be between 0 and 1")

    margins = sorted({0.0, *(case.margin for case in cases if case.margin is not None)})
    evidence_counts = sorted(
        {
            sum(score >= threshold for score in case.scores)
            for threshold in thresholds
            for case in cases
            if case.scores
        }
    )
    candidates_list = []
    for threshold in thresholds:
        for min_count in evidence_counts:
            if min_count < 1:
                continue
            for margin in margins:
                answerable_recall = sum(
                    _case_recall(case, threshold, min_count, margin)
                    for case in answerable
                ) / len(answerable)
                unknown_refusal_rate = sum(
                    not _accepted(case, threshold, min_count, margin)
                    for case in unknown
                ) / len(unknown)
                candidates_list.append(
                    ThresholdCandidate(
                        threshold=threshold,
                        min_effective_evidence_count=min_count,
                        margin_minimum=margin,
                        answerable_recall=answerable_recall,
                        unknown_refusal_rate=unknown_refusal_rate,
                        eligible=answerable_recall >= min_answerable_recall,
                    )
                )
    candidates = tuple(candidates_list)
    eligible = tuple(candidate for candidate in candidates if candidate.eligible)
    if not eligible:
        raise CalibrationError(
            "no candidate threshold preserves minimum answerable recall"
        )
    selected = min(
        eligible,
        key=lambda candidate: (
            -candidate.unknown_refusal_rate,
            -candidate.answerable_recall,
            -candidate.min_effective_evidence_count,
            -candidate.margin_minimum,
            -candidate.threshold,
        ),
    )
    return CalibrationResult(
        dataset_sha256=dataset_sha256 or _dataset_digest(cases),
        case_count=len(cases),
        answerable_case_count=len(answerable),
        unknown_case_count=len(unknown),
        min_answerable_recall=min_answerable_recall,
        eligible_thresholds=eligible,
        candidates=candidates,
        selected_threshold=selected.threshold,
        selected_min_effective_evidence_count=selected.min_effective_evidence_count,
        selected_margin_minimum=selected.margin_minimum,
        answerable_recall=selected.answerable_recall,
        unknown_refusal_rate=selected.unknown_refusal_rate,
    )
