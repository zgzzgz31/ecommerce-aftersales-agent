"""Labeled evaluations for knowledge-building behavior."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import sys
from typing import Any

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.knowledge.dialogue_extraction import DialogueKnowledgeExtractor
from app.config import settings
from app.knowledge.deduplication import (
    DialogueCanonicalMerger,
    NormalizedQa as DedupeQa,
    content_fingerprint,
    dedupe_groups,
    normalize_qa as normalize_dedupe_qa,
)
from app.knowledge.privacy import contains_pii
from app.knowledge.runtime_client import KnowledgeRuntimeClient
from app.knowledge.schemas import DialogueTranscript, DialogueTurn, ExtractedQa
from app.database import AsyncSessionLocal
from app.repositories.knowledge_repo import KnowledgeRepository
from knowledge_runtime.schemas import KnowledgeSearchRequest, KnowledgeSearchResponse


NormalizedQa = tuple[str, str, str, str]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def build_transcript(record: dict[str, Any]) -> DialogueTranscript:
    pending_users: list[tuple[int, str]] = []
    turns: list[DialogueTurn] = []
    last_assistant_id: int | None = None

    for message_id, message in enumerate(record["messages"], start=1):
        role = message["role"]
        if role == "user":
            pending_users.append((message_id, message["content"]))
        elif role == "assistant" and pending_users:
            turns.append(
                DialogueTurn(
                    user_message_ids=[item[0] for item in pending_users],
                    assistant_message_id=message_id,
                    question="\n".join(item[1] for item in pending_users),
                    answer=message["content"],
                )
            )
            pending_users = []
            last_assistant_id = message_id

    if last_assistant_id is None:
        raise ValueError(f"evaluation record {record['id']!r} has no complete turn")
    return DialogueTranscript(
        source_ref=str(record["id"]),
        turns=turns,
        last_assistant_id=last_assistant_id,
    )


def normalize_item(item: ExtractedQa | dict[str, Any]) -> NormalizedQa:
    values = item.model_dump() if isinstance(item, ExtractedQa) else item
    return tuple(
        str(values[field]).strip()
        for field in ("source_ref", "category", "question", "answer")
    )


async def evaluate_extraction(dataset: Path) -> int:
    extractor = DialogueKnowledgeExtractor()
    true_positive = 0
    false_positive = 0
    false_negative = 0
    pii_leaks = 0
    failed_cases = 0

    for record in load_jsonl(dataset):
        actual_items = await extractor.extract([build_transcript(record)])
        actual = Counter(normalize_item(item) for item in actual_items)
        expected = Counter(normalize_item(item) for item in record["expected"])
        matched = actual & expected
        case_true_positive = sum(matched.values())
        case_false_positive = sum((actual - expected).values())
        case_false_negative = sum((expected - actual).values())
        case_pii_leaks = sum(
            contains_pii(item.model_dump_json()) for item in actual_items
        )
        passed = (
            case_false_positive == 0
            and case_false_negative == 0
            and case_pii_leaks == 0
        )

        true_positive += case_true_positive
        false_positive += case_false_positive
        false_negative += case_false_negative
        pii_leaks += case_pii_leaks
        failed_cases += int(not passed)
        print(
            json.dumps(
                {
                    "id": record["id"],
                    "status": "PASS" if passed else "FAIL",
                    "true_positive": case_true_positive,
                    "false_positive": case_false_positive,
                    "false_negative": case_false_negative,
                    "pii_leaks": case_pii_leaks,
                    "actual": [list(item) for item in sorted(actual.elements())],
                    "expected": [list(item) for item in sorted(expected.elements())],
                },
                ensure_ascii=False,
            )
        )

    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    summary = {
        "precision": precision,
        "recall": recall,
        "pii_leaks": pii_leaks,
        "passed": failed_cases == 0 and pii_leaks == 0,
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["passed"] else 1


def _group_pairs(groups: list[list[int]]) -> set[tuple[int, int]]:
    return {
        pair
        for group in groups
        for pair in combinations(sorted(group), 2)
    }


def score_dedupe_groups(
    actual_groups: list[list[int]],
    expected_groups: list[list[int]],
    actual_conflict: bool,
    expected_conflict: bool,
) -> dict[str, int | bool]:
    actual_pairs = _group_pairs(actual_groups)
    expected_pairs = _group_pairs(expected_groups)
    return {
        "true_positive": len(actual_pairs & expected_pairs),
        "false_positive": len(actual_pairs - expected_pairs),
        "false_negative": len(expected_pairs - actual_pairs),
        "conflict_correct": actual_conflict == expected_conflict,
    }


def _dedupe_item(values: dict[str, Any]) -> DedupeQa:
    questions = values.get("questions")
    if questions is None:
        questions = [values["question"]]
    return normalize_dedupe_qa(
        DedupeQa(
            category=values["category"],
            questions=questions,
            answer=values["answer"],
        )
    )


async def evaluate_dedupe(dataset: Path) -> int:
    merger = DialogueCanonicalMerger()
    true_positive = 0
    false_positive = 0
    false_negative = 0
    correct_conflicts = 0
    failed_cases = 0
    records = load_jsonl(dataset)

    async with KnowledgeRuntimeClient(
        settings.knowledge_runtime_url,
        settings.knowledge_runtime_timeout_seconds,
    ) as runtime:
        for record in records:
            items = [_dedupe_item(item) for item in record["items"]]
            actual_groups = await dedupe_groups(
                items,
                runtime,
                settings.knowledge_dedupe_threshold,
                settings.knowledge_vectorize_batch_size,
            )
            actual_conflict = False
            actual_questions: list[str] = []
            actual_canonical: list[dict[str, str]] = []
            for group in actual_groups:
                unique_items = list(
                    {
                        content_fingerprint(items[index]): items[index]
                        for index in group
                    }.values()
                )
                canonical = await merger.merge(unique_items)
                actual_conflict = actual_conflict or canonical.conflict
                if not canonical.conflict:
                    actual_questions.extend(canonical.questions)
                    actual_canonical.append(
                        {
                            "category": canonical.category,
                            "answer": canonical.answer,
                        }
                    )

            expected = record["expected"]
            expected_groups = expected["groups"]
            expected_conflict = bool(expected.get("conflict", False))
            score = score_dedupe_groups(
                actual_groups,
                expected_groups,
                actual_conflict,
                expected_conflict,
            )
            expected_questions = expected.get("questions")
            questions_correct = (
                expected_questions is None
                or actual_questions == expected_questions
            )
            expected_canonical = expected["canonical"]
            canonical_correct = actual_canonical == expected_canonical
            passed = (
                score["false_positive"] == 0
                and score["false_negative"] == 0
                and score["conflict_correct"]
                and questions_correct
                and canonical_correct
            )

            true_positive += int(score["true_positive"])
            false_positive += int(score["false_positive"])
            false_negative += int(score["false_negative"])
            correct_conflicts += int(score["conflict_correct"])
            failed_cases += int(not passed)
            print(
                json.dumps(
                    {
                        "id": record["id"],
                        "status": "PASS" if passed else "FAIL",
                        "actual_groups": actual_groups,
                        "expected_groups": expected_groups,
                        "conflict_correct": score["conflict_correct"],
                        "questions_correct": questions_correct,
                        "canonical_correct": canonical_correct,
                    },
                    ensure_ascii=False,
                )
            )

    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    conflict_accuracy = correct_conflicts / max(len(records), 1)
    summary = {
        "pair_precision": precision,
        "pair_recall": recall,
        "threshold": settings.knowledge_dedupe_threshold,
        "conflict_accuracy": conflict_accuracy,
        "passed": failed_cases == 0,
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["passed"] else 1


def _distribution(scores: list[float]) -> dict[str, float | int | None]:
    if not scores:
        return {"count": 0, "min": None, "max": None, "mean": None}
    return {
        "count": len(scores),
        "min": min(scores),
        "max": max(scores),
        "mean": sum(scores) / len(scores),
    }


def _matches_expected_section(section_path: str | None, expected: str) -> bool:
    return expected in (section_path or "")


def recommend_retrieval_threshold(
    results: list[dict[str, Any]], current: float
) -> float | None:
    """Find the lowest observed threshold satisfying labeled critical/negative gates."""
    observed = sorted({score for result in results for _, score in result["candidates"]})
    for threshold in observed:
        critical_recalled = all(
            not result["critical"]
            or any(
                _matches_expected_section(section, result["expected_section"])
                and score >= threshold
                for section, score in result["candidates"]
            )
            for result in results
            if result["relevant"]
        )
        negatives_rejected = all(
            result["relevant"]
            or not any(score >= threshold for _, score in result["candidates"])
            for result in results
        )
        if critical_recalled and negatives_rejected:
            return threshold
    return None


async def evaluate_retrieval(dataset: Path) -> int:
    """Evaluate dense Top-5 retrieval against labeled section-level relevance."""
    records = load_jsonl(dataset)
    results: list[dict[str, Any]] = []
    timeout = httpx.Timeout(settings.knowledge_runtime_timeout_seconds)
    async with httpx.AsyncClient(
        base_url=settings.knowledge_runtime_url, timeout=timeout
    ) as client:
        async with AsyncSessionLocal() as session:
            repository = KnowledgeRepository(session)
            for record in records:
                response = await client.post(
                    "/v1/knowledge/search",
                    json=KnowledgeSearchRequest(
                        dense_query=record["query"],
                        bm25_query=record["query"],
                        strategy="dense",
                        limit=5,
                    ).model_dump(),
                )
                response.raise_for_status()
                hits = KnowledgeSearchResponse.model_validate(response.json()).hits
                rows = await repository.get_done_by_ids([hit.id for hit in hits])
                candidates = [
                    (rows[hit.id].section_path, hit.score)
                    for hit in hits
                    if hit.id in rows
                ]
                expected_section = record["expected_section"]
                first_hit = next(
                    (
                        index + 1
                        for index, (section, _) in enumerate(candidates)
                        if expected_section is not None
                        and _matches_expected_section(section, expected_section)
                    ),
                    None,
                )
                result = {
                    "query": record["query"],
                    "expected_section": expected_section,
                    "relevant": bool(record["relevant"]),
                    "critical": bool(record["critical"]),
                    "top_5": [section for section, _ in candidates],
                    "scores": [score for _, score in candidates],
                    "candidates": candidates,
                    "first_hit": first_hit,
                }
                results.append(result)
                print(json.dumps({key: value for key, value in result.items() if key != "candidates"}, ensure_ascii=False))

    positives = [result for result in results if result["relevant"]]
    negatives = [result for result in results if not result["relevant"]]
    current = settings.knowledge_retrieval_min_score
    recall_at_five = sum(result["first_hit"] is not None for result in positives) / max(len(positives), 1)
    first_hit_rate = sum(result["first_hit"] == 1 for result in positives) / max(len(positives), 1)
    negative_rejection_rate = sum(
        not any(score >= current for _, score in result["candidates"])
        for result in negatives
    ) / max(len(negatives), 1)
    recommendation = recommend_retrieval_threshold(results, current)
    critical_passed = all(
        any(
            _matches_expected_section(section, result["expected_section"])
            and score >= current
            for section, score in result["candidates"]
        )
        for result in positives
        if result["critical"]
    )
    negatives_passed = all(
        not any(score >= current for _, score in result["candidates"])
        for result in negatives
    )
    summary = {
        "passed": critical_passed and negatives_passed,
        "critical_positives_passed": critical_passed,
        "labeled_negatives_passed": negatives_passed,
        "recall_at_5": recall_at_five,
        "first_hit_rate": first_hit_rate,
        "positive_score_distribution": _distribution(
            [score for result in positives for _, score in result["candidates"]]
        ),
        "negative_score_distribution": _distribution(
            [score for result in negatives for _, score in result["candidates"]]
        ),
        "negative_rejection_rate": negative_rejection_rate,
        "current_min_score": current,
        "recommended_min_score": recommendation,
        "update_knowledge_retrieval_min_score": (
            recommendation if recommendation is not None and recommendation != current else None
        ),
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["passed"] else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    extraction = subcommands.add_parser("extraction")
    extraction.add_argument("--dataset", type=Path, required=True)
    dedupe = subcommands.add_parser("dedupe")
    dedupe.add_argument("--dataset", type=Path, required=True)
    retrieval = subcommands.add_parser("retrieval")
    retrieval.add_argument("--dataset", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.command == "extraction":
        return asyncio.run(evaluate_extraction(args.dataset))
    if args.command == "dedupe":
        return asyncio.run(evaluate_dedupe(args.dataset))
    if args.command == "retrieval":
        return asyncio.run(evaluate_retrieval(args.dataset))
    raise ValueError(f"unsupported evaluation command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
