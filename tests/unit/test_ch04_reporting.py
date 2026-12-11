"""Report artifact tests for the ch04 evaluator."""

from datetime import datetime, timezone
import json

import pytest

from app.evaluation.metrics import aggregate_strategy_results
import app.evaluation.reporting as reporting
from app.evaluation.reporting import write_report
from app.evaluation.schemas import (
    CalibrationCandidate,
    CalibrationResult,
    EvaluationCaseResult,
    EvaluationReport,
    FaithfulnessJudgment,
    ModelNames,
    StrategyCaseResult,
)


STRATEGIES = ("dense", "bm25", "hybrid", "hybrid_rerank")


def _strategy_result(strategy: str) -> StrategyCaseResult:
    return StrategyCaseResult(
        case_id="A01",
        bucket="A_policy",
        difficulty="easy",
        strategy=strategy,
        answerable=True,
        relevant_chunk_ids=frozenset({11}),
        retrieved_chunk_ids=(11, 12),
        retrieved_scores=(0.91, 0.72),
        answer="七天内可以申请退货。[1]",
        refused=False,
        faithfulness=FaithfulnessJudgment(
            faithful=True,
            reason="答案由证据直接支持",
        ),
        evidence=(
            {
                "citation": 1,
                "chunk_id": 11,
                "score": 0.91,
                "section_path": "退换货政策 > 退货期限",
                "content_type": "faq",
                "question": "多久可以退货",
                "answer": "签收后七天内可以申请退货。",
            },
        ),
    )


def _report() -> EvaluationReport:
    per_strategy = {
        strategy: _strategy_result(strategy) for strategy in STRATEGIES
    }
    aggregates = {
        strategy: aggregate_strategy_results([result])
        for strategy, result in per_strategy.items()
    }
    return EvaluationReport(
        run_id="20260920T010203Z",
        started_at=datetime(2026, 9, 20, 1, 2, 0, tzinfo=timezone.utc),
        completed_at=datetime(2026, 9, 20, 1, 2, 3, tzinfo=timezone.utc),
        dataset_path="evals/ch04/retrieval-v1.jsonl",
        dataset_sha256="a" * 64,
        models=ModelNames(
            embedding="BAAI/bge-m3",
            reranker="BAAI/bge-reranker-v2-m3",
            llm="deepseek-flash",
            judge="deepseek-flash",
        ),
        calibration=CalibrationResult(
            threshold=0.55,
            min_answerable_recall=0.90,
            candidates=(
                CalibrationCandidate(
                    threshold=0.55,
                    answerable_recall=0.925,
                    unknown_rejection_rate=0.8,
                    eligible=True,
                ),
            ),
        ),
        strategies=aggregates,
        cases=(
            EvaluationCaseResult(
                case_id="A01",
                bucket="A_policy",
                difficulty="easy",
                query="七天还能退吗",
                answerable=True,
                relevant_chunk_ids=frozenset({11}),
                strategies=per_strategy,
            ),
        ),
    )


def test_reporting_writes_one_matching_timestamped_pair_and_latest_pair(tmp_path):
    written = write_report(_report(), tmp_path)

    timestamped = sorted(path.name for path in tmp_path.glob("report-*"))
    assert timestamped == [
        "report-20260920T010203Z.json",
        "report-20260920T010203Z.md",
    ]
    assert written.json_path.endswith(timestamped[0])
    assert written.markdown_path.endswith(timestamped[1])
    assert (tmp_path / "latest.json").read_bytes() == (
        tmp_path / timestamped[0]
    ).read_bytes()
    assert (tmp_path / "latest.md").read_bytes() == (
        tmp_path / timestamped[1]
    ).read_bytes()
    assert not list(tmp_path.glob("*.tmp"))


def test_json_and_markdown_include_reproducibility_and_numeric_results(tmp_path):
    write_report(_report(), tmp_path)

    payload = json.loads((tmp_path / "latest.json").read_text(encoding="utf-8"))
    markdown = (tmp_path / "latest.md").read_text(encoding="utf-8")

    assert payload["run_id"] == "20260920T010203Z"
    assert payload["dataset_sha256"] == "a" * 64
    assert payload["models"]["llm"] == "deepseek-flash"
    assert payload["calibration"]["threshold"] == 0.55
    assert payload["calibration"]["candidates"][0]["answerable_recall"] == 0.925
    assert set(payload["strategies"]) == set(STRATEGIES)
    assert payload["strategies"]["dense"]["overall"]["recall_at_10"] == 1.0
    assert payload["cases"][0]["strategies"]["hybrid_rerank"]["faithful"] is True
    assert "query" not in payload["cases"][0]
    serialized = json.dumps(payload, ensure_ascii=False)
    for prohibited in (
        "七天还能退吗",
        "七天内可以申请退货",
        "多久可以退货",
        "签收后七天内可以申请退货",
        "答案由证据直接支持",
    ):
        assert prohibited not in serialized
        assert prohibited not in markdown

    assert "# ch04 Evaluation 20260920T010203Z" in markdown
    assert "`" + "a" * 64 + "`" in markdown
    assert "## Overall" in markdown
    assert "## Buckets" in markdown
    assert "## Difficulties" in markdown
    assert "## Calibration" in markdown
    assert "## Per-case Results" in markdown
    assert "| hybrid_rerank |" in markdown
    assert "0.925000" in markdown
    assert "A_policy" in markdown
    assert "A01" in markdown


def test_publish_failure_restores_previous_generation_without_partial_run(
    tmp_path, monkeypatch
):
    old_json = '{"run_id":"previous"}\n'
    old_markdown = "# previous\n"
    (tmp_path / "latest.json").write_text(old_json, encoding="utf-8")
    (tmp_path / "latest.md").write_text(old_markdown, encoding="utf-8")
    real_replace = reporting.os.replace
    call_count = 0

    def fail_second_replace(source, destination):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise OSError("injected publication failure")
        real_replace(source, destination)

    monkeypatch.setattr(reporting.os, "replace", fail_second_replace)

    with pytest.raises(OSError, match="injected publication failure"):
        write_report(_report(), tmp_path)

    assert not list(tmp_path.glob("report-20260920T010203Z.*"))
    assert (tmp_path / "latest.json").read_text(encoding="utf-8") == old_json
    assert (tmp_path / "latest.md").read_text(encoding="utf-8") == old_markdown
    assert not list(tmp_path.glob("*.tmp"))


def test_staging_failure_cleans_previously_staged_files(tmp_path, monkeypatch):
    real_stage_write = reporting._stage_write
    call_count = 0

    def fail_second_stage(path, content):
        nonlocal call_count
        call_count += 1
        if call_count == 2:
            raise OSError("injected staging failure")
        return real_stage_write(path, content)

    monkeypatch.setattr(reporting, "_stage_write", fail_second_stage)

    with pytest.raises(OSError, match="injected staging failure"):
        write_report(_report(), tmp_path)

    assert list(tmp_path.iterdir()) == []
