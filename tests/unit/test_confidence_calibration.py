import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from app.evaluation.confidence_calibration import (
    CalibrationCase,
    CalibrationError,
    calibrate_thresholds,
)


def test_calibration_excludes_low_recall_and_selects_max_unknown_refusal():
    cases = [
        CalibrationCase(case_id="a1", answerable=True, rerank_top1=0.9,
                        retrieved_chunk_ids=(1,), relevant_chunk_ids=frozenset({1})),
        CalibrationCase(case_id="a2", answerable=True, rerank_top1=0.8,
                        retrieved_chunk_ids=(2,), relevant_chunk_ids=frozenset({2})),
        CalibrationCase(case_id="u1", answerable=False, rerank_top1=0.7),
        CalibrationCase(case_id="u2", answerable=False, rerank_top1=0.2),
    ]

    result = calibrate_thresholds(cases, [0.3, 0.75, 0.85])

    assert sorted({candidate.threshold for candidate in result.eligible_thresholds}) == [0.3, 0.75]
    assert result.selected_threshold == 0.75
    assert result.answerable_recall == 1.0
    assert result.unknown_refusal_rate == 1.0


def test_calibration_uses_evidence_count_and_top1_top2_margin():
    cases = [
        CalibrationCase(
            case_id="answerable-1", answerable=True, rerank_scores=(0.9, 0.8),
            retrieved_chunk_ids=(1, 2), relevant_chunk_ids=frozenset({1}),
        ),
        CalibrationCase(
            case_id="answerable-2", answerable=True, rerank_scores=(0.85, 0.7),
            retrieved_chunk_ids=(3, 4), relevant_chunk_ids=frozenset({3}),
        ),
        CalibrationCase(
            case_id="unknown-single", answerable=False, rerank_scores=(0.8,),
            retrieved_chunk_ids=(5,),
        ),
        CalibrationCase(
            case_id="unknown-weak-margin", answerable=False, rerank_scores=(0.82, 0.81),
            retrieved_chunk_ids=(6, 7),
        ),
    ]

    result = calibrate_thresholds(cases, [0.7, 0.8, 0.85], min_answerable_recall=1.0)

    assert result.selected_min_effective_evidence_count == 2
    assert result.selected_margin_minimum == pytest.approx(0.1)
    assert result.answerable_recall == 1.0
    assert result.unknown_refusal_rate == 1.0


def test_calibration_fails_when_no_threshold_preserves_minimum_recall():
    cases = [
        CalibrationCase(case_id="a1", answerable=True, rerank_top1=0.4,
                        retrieved_chunk_ids=(1,), relevant_chunk_ids=frozenset({1})),
        CalibrationCase(case_id="a2", answerable=True, rerank_top1=0.3,
                        retrieved_chunk_ids=(2,), relevant_chunk_ids=frozenset({2})),
        CalibrationCase(case_id="u1", answerable=False, rerank_top1=0.2),
    ]

    with pytest.raises(CalibrationError, match="no candidate threshold preserves"):
        calibrate_thresholds(cases, [0.5], min_answerable_recall=0.90)


def test_cli_reads_explicit_report_and_validates_hash_and_case_ids(tmp_path):
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(
        '{"id":"a1","answerable":true,"ground_truth":[{"section_path_suffix":" > A","answer_contains":"x"}]}\n'
        '{"id":"u1","answerable":false,"ground_truth":[]}\n',
        encoding="utf-8",
    )
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    report = tmp_path / "retrieval-only.json"
    report.write_text(
        json.dumps(
            {
                "dataset_sha256": digest,
                "retrieval_only": True,
                "cases": [
                    {
                        "case_id": "a1",
                        "answerable": True,
                        "ground_truth": [{"section_path_suffix": " > A", "answer_contains": "x"}],
                        "relevant_chunk_ids": [1],
                        "strategies": {
                            "hybrid_rerank": {
                                "retrieved_scores": [0.8],
                                "retrieved_chunk_ids": [1],
                            }
                        },
                    },
                    {
                        "case_id": "u1",
                        "answerable": False,
                        "ground_truth": [],
                        "relevant_chunk_ids": [],
                        "strategies": {
                            "hybrid_rerank": {
                                "retrieved_scores": [0.2],
                                "retrieved_chunk_ids": [2],
                            }
                        },
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    artifact = tmp_path / "threshold.json"
    command = [
        sys.executable,
        str(Path(__file__).parents[2] / "scripts" / "calibrate_confidence.py"),
        "--dataset",
        str(dataset),
        "--report",
        str(report),
        "--output",
        str(artifact),
    ]

    completed = subprocess.run(command, capture_output=True, text=True, check=False)

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    assert payload["dataset_sha256"] == digest
    assert payload["case_count"] == 2
    assert payload["selected_configuration"]["rerank_top1_minimum"] == 0.8
    assert "min_effective_evidence_count" in payload["selected_configuration"]
    assert "top1_top2_margin_minimum" in payload["selected_configuration"]
    assert payload["candidate_count"] >= len(payload["candidates"])
    assert len(payload["candidates"]) <= 100
    assert payload["source_report_type"] == "retrieval_only"

    report.write_text(report.read_text(encoding="utf-8").replace(digest, "0" * 64), encoding="utf-8")
    invalid_artifact = tmp_path / "invalid-threshold.json"
    invalid = subprocess.run(
        [*command[:-1], str(invalid_artifact)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert invalid.returncode == 1
    assert "SHA-256" in invalid.stderr
    assert not invalid_artifact.exists()

    report.write_text(
        report.read_text(encoding="utf-8")
        .replace("0" * 64, digest)
        .replace("\"case_id\": \"u1\"", "\"case_id\": \"u2\""),
        encoding="utf-8",
    )
    mismatched_cases = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )
    assert mismatched_cases.returncode == 1
    assert "case IDs" in mismatched_cases.stderr

    report_payload = json.loads(report.read_text(encoding="utf-8"))
    report_payload["cases"][1]["case_id"] = "a1"
    report.write_text(json.dumps(report_payload), encoding="utf-8")
    duplicate_cases = subprocess.run(command, capture_output=True, text=True, check=False)
    assert duplicate_cases.returncode == 1
    assert "unique" in duplicate_cases.stderr

    report_payload["cases"][1]["case_id"] = "u1"
    report_payload["cases"][1]["answerable"] = True
    report.write_text(json.dumps(report_payload), encoding="utf-8")
    mismatched_labels = subprocess.run(command, capture_output=True, text=True, check=False)
    assert mismatched_labels.returncode == 1
    assert "answerable label" in mismatched_labels.stderr

    report_payload["cases"][1]["answerable"] = False
    report_payload["cases"][1]["ground_truth"] = [{"section_path_suffix": " > A", "answer_contains": "tampered"}]
    report.write_text(json.dumps(report_payload), encoding="utf-8")
    mismatched_selectors = subprocess.run(command, capture_output=True, text=True, check=False)
    assert mismatched_selectors.returncode == 1
    assert "ground-truth selectors" in mismatched_selectors.stderr


def test_cli_accepts_hash_matched_full_evaluation_report_with_resolved_chunk_ids(tmp_path):
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(
        '{"id":"a1","answerable":true,"ground_truth":[{"section_path_suffix":" > A","answer_contains":"x"}]}\n'
        '{"id":"u1","answerable":false,"ground_truth":[]}\n',
        encoding="utf-8",
    )
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    report = tmp_path / "evaluation.json"
    report.write_text(
        json.dumps(
            {
                "dataset_sha256": digest,
                "strategies": {
                    strategy: {"overall": {"faithfulness": 0.9}}
                    for strategy in ("dense", "bm25", "hybrid", "hybrid_rerank")
                },
                "cases": [
                    {
                        "case_id": "a1", "answerable": True,
                        "relevant_chunk_ids": [1],
                        "strategies": {"hybrid_rerank": {"retrieved_scores": [0.8, 0.7], "retrieved_chunk_ids": [1, 2]}},
                    },
                    {
                        "case_id": "u1", "answerable": False,
                        "relevant_chunk_ids": [],
                        "strategies": {"hybrid_rerank": {"retrieved_scores": [0.2], "retrieved_chunk_ids": [3]}},
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    artifact = tmp_path / "threshold.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).parents[2] / "scripts" / "calibrate_confidence.py"),
            "--dataset", str(dataset), "--report", str(report), "--output", str(artifact),
        ],
        capture_output=True, text=True, check=False,
    )

    assert completed.returncode == 0, completed.stderr
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    assert payload["source_report_type"] == "evaluation"
    assert payload["runtime_enabled"] is True


def test_cli_does_not_enable_runtime_from_report_without_four_strategy_faithfulness(tmp_path):
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(
        '{"id":"a1","answerable":true,"ground_truth":[{"section_path_suffix":" > A","answer_contains":"x"}]}\n'
        '{"id":"u1","answerable":false,"ground_truth":[]}\n',
        encoding="utf-8",
    )
    digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
    report = tmp_path / "incomplete.json"
    report.write_text(
        json.dumps({
            "dataset_sha256": digest,
            "cases": [
                {"case_id": "a1", "answerable": True, "relevant_chunk_ids": [1], "strategies": {"hybrid_rerank": {"retrieved_scores": [0.8], "retrieved_chunk_ids": [1]}}},
                {"case_id": "u1", "answerable": False, "relevant_chunk_ids": [], "strategies": {"hybrid_rerank": {"retrieved_scores": [0.2], "retrieved_chunk_ids": [3]}}},
            ],
        }),
        encoding="utf-8",
    )
    artifact = tmp_path / "threshold.json"
    completed = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).parents[2] / "scripts" / "calibrate_confidence.py"),
            "--dataset", str(dataset), "--report", str(report), "--output", str(artifact),
        ],
        capture_output=True, text=True, check=False,
    )

    assert completed.returncode == 1
    assert "four-strategy faithfulness" in completed.stderr
    assert not artifact.exists()
