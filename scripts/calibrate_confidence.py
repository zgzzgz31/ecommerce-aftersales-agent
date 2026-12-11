"""Calibrate a confidence threshold from hash-matched ch04 retrieval observations."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.evaluation.confidence_calibration import CalibrationCase, calibrate_thresholds


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument(
        "--report",
        type=Path,
        default=PROJECT_ROOT / "reports" / "ch04" / "latest.json",
        help="retrieval observation report (default: reports/ch04/latest.json)",
    )
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def _load_observations(
    report_path: Path,
    dataset_sha256: str,
    expected_cases: dict[str, dict],
):
    if not report_path.is_file():
        raise ValueError(f"retrieval observations not found: {report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    retrieval_only = bool(report.get("retrieval_only"))
    if not retrieval_only:
        expected_strategies = {"dense", "bm25", "hybrid", "hybrid_rerank"}
        strategies = report.get("strategies")
        if not isinstance(strategies, dict) or set(strategies) != expected_strategies:
            raise ValueError("full evaluation report requires four-strategy faithfulness metrics")
        for strategy in expected_strategies:
            overall = strategies[strategy].get("overall")
            faithfulness = overall.get("faithfulness") if isinstance(overall, dict) else None
            if not isinstance(faithfulness, (int, float)) or not 0 <= faithfulness <= 1:
                raise ValueError("full evaluation report requires four-strategy faithfulness metrics")
    if report.get("dataset_sha256") != dataset_sha256:
        raise ValueError(
            "ch04 retrieval report dataset SHA-256 does not match the supplied dataset"
        )
    report_cases = report.get("cases", [])
    report_ids = [case.get("case_id") for case in report_cases]
    if any(case_id is None for case_id in report_ids) or len(report_ids) != len(set(report_ids)):
        raise ValueError("ch04 retrieval report case IDs must be unique")
    if set(report_ids) != set(expected_cases):
        raise ValueError("ch04 retrieval report case IDs do not match the supplied dataset")
    observations = []
    for case in report_cases:
        expected = expected_cases[case["case_id"]]
        if case.get("answerable") != expected.get("answerable"):
            raise ValueError(
                f"ch04 retrieval report answerable label does not match dataset for {case['case_id']}"
            )
        relevant_ids = case.get("relevant_chunk_ids", [])
        if not isinstance(relevant_ids, list) or len(relevant_ids) != len(set(relevant_ids)):
            raise ValueError(
                f"ch04 retrieval report relevant chunk IDs are invalid for {case['case_id']}"
            )
        expected_relevant = expected.get("relevant_chunk_ids")
        if expected_relevant is not None and relevant_ids != expected_relevant:
            raise ValueError(
                f"ch04 retrieval report relevant chunk IDs do not match dataset for {case['case_id']}"
            )
        expected_ground_truth = expected.get("ground_truth")
        if expected_ground_truth is not None:
            report_ground_truth = case.get("ground_truth")
            if report_ground_truth is None and not retrieval_only:
                # Full ch04 reports record the evaluator-resolved chunk IDs;
                # the dataset hash and per-case labels bind those IDs to this run.
                if case["answerable"] and not relevant_ids:
                    raise ValueError(
                        f"full evaluation report is missing relevant chunk IDs for {case['case_id']}"
                    )
            elif report_ground_truth != expected_ground_truth:
                raise ValueError(
                    f"ch04 retrieval report ground-truth selectors do not match dataset for {case['case_id']}"
                )
        elif "ground_truth" not in case:
            raise ValueError(
                f"ch04 retrieval report must include canonical ground-truth metadata for {case['case_id']}"
            )
        result = case["strategies"]["hybrid_rerank"]
        scores = result.get("retrieved_scores", [])
        observations.append(
            CalibrationCase(
                case_id=case["case_id"],
                answerable=case["answerable"],
                rerank_top1=scores[0] if scores else None,
                rerank_scores=tuple(scores),
                retrieved_chunk_ids=tuple(result.get("retrieved_chunk_ids", [])),
                relevant_chunk_ids=frozenset(relevant_ids),
            )
        )
    return observations


async def _run(args: argparse.Namespace) -> dict:
    raw_dataset = args.dataset.read_bytes()
    digest = hashlib.sha256(raw_dataset).hexdigest()
    dataset = [
        json.loads(line)
        for line in raw_dataset.decode("utf-8").splitlines()
        if line.strip()
    ]
    if not dataset:
        raise ValueError("evaluation dataset is empty")
    dataset_ids = [item.get("id") for item in dataset]
    if any(case_id is None for case_id in dataset_ids) or len(dataset_ids) != len(set(dataset_ids)):
        raise ValueError("evaluation dataset case IDs must be unique")
    expected_cases = {item["id"]: item for item in dataset}
    report_path = args.report
    observations = _load_observations(
        report_path, digest, expected_cases
    )
    result = calibrate_thresholds(
        observations,
        sorted(
            {
                case.rerank_top1
                for case in observations
                if case.rerank_top1 is not None
            }
        ),
        dataset_sha256=digest,
    )
    payload = {
        "schema_version": 1,
        "dataset_path": args.dataset.as_posix(),
        "dataset_sha256": result.dataset_sha256,
        "source_report_type": (
            "retrieval_only" if json.loads(report_path.read_text(encoding="utf-8")).get("retrieval_only") else "evaluation"
        ),
        "case_count": result.case_count,
        "answerable_case_count": result.answerable_case_count,
        "unknown_case_count": result.unknown_case_count,
        "feature_semantics": {
            "rerank_top1": "first score in hybrid_rerank retrieved_scores",
            "effective_evidence_count": "evidence scores >= selected top1 threshold",
            "top1_top2_margin": "top1 score minus top2 score; top1 when only one result",
            "answerable_recall": "mean relevant-chunk recall@10 among answerable cases",
        },
        "selected_configuration": {
            "rerank_top1_minimum": result.selected_threshold,
            "min_effective_evidence_count": result.selected_min_effective_evidence_count,
            "top1_top2_margin_minimum": result.selected_margin_minimum,
            "min_answerable_recall": result.min_answerable_recall,
        },
        "answerable_recall": result.answerable_recall,
        "unknown_refusal_rate": result.unknown_refusal_rate,
        "eligible_threshold_count": len(result.eligible_thresholds),
        "candidate_count": len(result.candidates),
        "eligible_thresholds": [
            candidate.__dict__ for candidate in result.eligible_thresholds[:100]
        ],
        "candidates": [candidate.__dict__ for candidate in result.candidates[:100]],
        "runtime_enabled": not json.loads(report_path.read_text(encoding="utf-8")).get("retrieval_only", False),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"status": "ok", "artifact": args.output.as_posix(), **payload}


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = asyncio.run(_run(args))
    except Exception as exc:
        print(
            json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False),
            file=sys.stderr,
        )
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
