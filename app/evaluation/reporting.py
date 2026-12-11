"""Atomic JSON and Markdown report generation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from typing import Any

from app.evaluation.schemas import EvaluationReport, MetricSummary, WrittenReports


def _stage_write(path: Path, content: str) -> Path:
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
            temporary = Path(handle.name)
        return temporary
    except Exception:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
        raise


def _restore(path: Path, content: bytes | None) -> None:
    if content is None:
        path.unlink(missing_ok=True)
        return
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
            temporary = Path(handle.name)
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _public_report_payload(report: EvaluationReport) -> dict[str, Any]:
    payload = report.model_dump(
        mode="json",
        exclude={"cases"},
    )
    payload["cases"] = [
        {
            "case_id": case.case_id,
            "bucket": case.bucket,
            "difficulty": case.difficulty,
            "answerable": case.answerable,
            "relevant_chunk_ids": sorted(case.relevant_chunk_ids),
            "strategies": {
                strategy: {
                    "retrieved_chunk_ids": list(result.retrieved_chunk_ids),
                    "retrieved_scores": list(result.retrieved_scores),
                    "refused": result.refused,
                    "faithful": result.faithfulness.faithful,
                }
                for strategy, result in case.strategies.items()
            },
        }
        for case in report.cases
    ]
    return payload


def _number(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.6f}"


def _metric_row(label: str, metrics: MetricSummary) -> str:
    values = [
        label,
        str(metrics.case_count),
        _number(metrics.recall_at_1),
        _number(metrics.recall_at_5),
        _number(metrics.recall_at_10),
        _number(metrics.mrr_at_10),
        _number(metrics.answer_coverage),
        _number(metrics.unknown_refusal_rate),
        _number(metrics.faithfulness),
    ]
    return "| " + " | ".join(values) + " |"


def _metric_table(rows: list[tuple[str, MetricSummary]]) -> list[str]:
    return [
        "| Group | Cases | R@1 | R@5 | R@10 | MRR@10 | Answer coverage | Unknown refusal | Faithfulness |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *[_metric_row(label, metrics) for label, metrics in rows],
    ]


def render_markdown(report: EvaluationReport) -> str:
    lines = [
        f"# ch04 Evaluation {report.run_id}",
        "",
        f"- Dataset: `{report.dataset_path}`",
        f"- Dataset SHA-256: `{report.dataset_sha256}`",
        f"- Started (UTC): `{report.started_at.isoformat()}`",
        f"- Completed (UTC): `{report.completed_at.isoformat()}`",
        f"- Embedding: `{report.models.embedding}`",
        f"- Reranker: `{report.models.reranker}`",
        f"- LLM: `{report.models.llm}`",
        f"- Judge: `{report.models.judge}`",
        "",
        "## Overall",
        "",
        *_metric_table(
            [
                (strategy, aggregate.overall)
                for strategy, aggregate in report.strategies.items()
            ]
        ),
        "",
        "## Buckets",
        "",
    ]
    for strategy, aggregate in report.strategies.items():
        lines.extend(
            [
                f"### {strategy}",
                "",
                *_metric_table(list(aggregate.buckets.items())),
                "",
            ]
        )

    lines.extend(["## Difficulties", ""])
    for strategy, aggregate in report.strategies.items():
        lines.extend(
            [
                f"### {strategy}",
                "",
                *_metric_table(list(aggregate.difficulties.items())),
                "",
            ]
        )

    lines.extend(
        [
            "## Calibration",
            "",
            f"Selected threshold: `{report.calibration.threshold}`",
            f"Minimum answerable Top-10 recall: `{report.calibration.min_answerable_recall:.6f}`",
            "",
            "| Threshold | Answerable R@10 | Unknown rejection | Eligible |",
            "|---:|---:|---:|:---:|",
        ]
    )
    for candidate in report.calibration.candidates:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(candidate.threshold),
                    f"{candidate.answerable_recall:.6f}",
                    f"{candidate.unknown_rejection_rate:.6f}",
                    "yes" if candidate.eligible else "no",
                ]
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## Per-case Results",
            "",
            "| Case | Bucket | Difficulty | Strategy | R@10 | MRR@10 | Refused | Faithful |",
            "|---|---|---|---|---:|---:|:---:|:---:|",
        ]
    )
    for case in report.cases:
        for strategy, result in case.strategies.items():
            recall = (
                len(result.relevant_chunk_ids.intersection(result.retrieved_chunk_ids[:10]))
                / len(result.relevant_chunk_ids)
                if result.relevant_chunk_ids
                else None
            )
            reciprocal_rank = next(
                (
                    1.0 / rank
                    for rank, chunk_id in enumerate(
                        result.retrieved_chunk_ids[:10], start=1
                    )
                    if chunk_id in result.relevant_chunk_ids
                ),
                0.0 if result.relevant_chunk_ids else None,
            )
            lines.append(
                "| "
                + " | ".join(
                    [
                        case.case_id,
                        case.bucket,
                        case.difficulty,
                        strategy,
                        _number(recall),
                        _number(reciprocal_rank),
                        "yes" if result.refused else "no",
                        "yes" if result.faithfulness.faithful else "no",
                    ]
                )
                + " |"
            )
    return "\n".join(lines) + "\n"


def write_report(report: EvaluationReport, output_dir: str | Path) -> WrittenReports:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / f"report-{report.run_id}.json"
    markdown_path = output / f"report-{report.run_id}.md"
    latest_json = output / "latest.json"
    latest_markdown = output / "latest.md"

    json_content = json.dumps(
        _public_report_payload(report),
        ensure_ascii=False,
        indent=2,
    ) + "\n"
    markdown_content = render_markdown(report)
    publications = (
        (json_path, json_content),
        (markdown_path, markdown_content),
        (latest_json, json_content),
        (latest_markdown, markdown_content),
    )
    originals = {
        path: path.read_bytes() if path.exists() else None
        for path, _content in publications
    }
    staged: dict[Path, Path] = {}
    published: list[Path] = []
    try:
        for path, content in publications:
            staged[path] = _stage_write(path, content)
        for path, _content in publications:
            os.replace(staged[path], path)
            staged.pop(path)
            published.append(path)
    except Exception:
        for temporary in staged.values():
            temporary.unlink(missing_ok=True)
        for path in reversed(published):
            _restore(path, originals[path])
        raise

    return WrittenReports(
        json_path=str(json_path),
        markdown_path=str(markdown_path),
        latest_json_path=str(latest_json),
        latest_markdown_path=str(latest_markdown),
    )
