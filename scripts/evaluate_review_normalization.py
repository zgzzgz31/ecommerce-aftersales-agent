"""Score model-backed review duplicate decisions against a labeled JSONL set."""

import argparse
import asyncio
import json
from pathlib import Path

from app.config import settings
from app.knowledge.review_normalization import ReviewNormalizationService


async def evaluate(dataset: Path) -> dict:
    service = ReviewNormalizationService()
    cases = [json.loads(line) for line in dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    decisions = []
    correct = false_merges = 0
    for case in cases:
        result = await service.normalize(
            case["question"],
            evidence=[],
            candidates=[{"id": 1, "normalized_question": case["candidate"]}],
        )
        predicted = "paraphrase" if result.duplicate_candidate_id == 1 else "non_paraphrase"
        expected = case["label"]
        is_correct = predicted == expected
        correct += int(is_correct)
        false_merges += int(expected == "non_paraphrase" and predicted == "paraphrase")
        decisions.append({
            "case_id": case["case_id"],
            "category": case["category"],
            "expected": expected,
            "predicted": predicted,
            "correct": is_correct,
            "rationale": case.get("rationale", ""),
            "normalized_question": result.normalized_question,
        })
    return {
        "dataset": dataset.as_posix(),
        "model": settings.extraction_model,
        "case_count": len(cases),
        "accuracy": correct / len(cases) if cases else 0.0,
        "false_merge_count": false_merges,
        "per_case": decisions,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    report = asyncio.run(evaluate(args.dataset))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
