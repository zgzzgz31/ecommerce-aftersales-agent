"""Apply explicit human decisions to a new training-only derivative."""

from __future__ import annotations

from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import shutil
import zipfile

from app.knowledge.privacy import contains_pii, redact_pii
from app.topics.taxonomy import load_taxonomy, validate_labels
from scripts.prepare_ch10_dataset import normalized
from topic_training.data import read_jsonl, sha256, verify_dataset


def _decisions(group: object, count: int, prefix: str, allowed: set[str]) -> list[dict]:
    expected = {f"{prefix}{number:02}" for number in range(1, count + 1)}
    if not isinstance(group, dict) or set(group) != expected:
        raise ValueError(f"Incomplete {prefix} decision coverage")
    result = []
    for candidate_id in sorted(expected):
        entry = group[candidate_id]
        if (not isinstance(entry, dict) or entry.get("decision") not in allowed
                or not isinstance(entry.get("reason"), str) or not entry["reason"].strip()):
            raise ValueError(f"Invalid decision for {candidate_id}")
        result.append(entry)
    return result


def _count(rows: list[dict], labels: tuple[str, ...], original_input: int) -> dict:
    positives = Counter(label for row in rows for label in row["labels"])
    return {"input_rows": original_input, "output_rows": len(rows),
            "positive_labels": {label: positives[label] for label in labels},
            "label_cardinality": {str(k): v for k, v in sorted(Counter(len(row["labels"]) for row in rows).items())}}


def record_confirmed_batch(root: Path, output: Path, *, reviewer: str, reviewed_at: str,
                           provenance: str, near_decision: str, privacy_decision: str) -> dict:
    """Record an explicit whole-list confirmation with source-bound candidate IDs."""
    if output.exists():
        raise ValueError("Decision output already exists")
    if not reviewer.strip() or not provenance.strip():
        raise ValueError("Reviewer and provenance are required")
    verification = verify_dataset(root, load_taxonomy())
    if near_decision not in {"same_source", "independent", "uncertain"}:
        raise ValueError("Invalid near-duplicate decision")
    if privacy_decision not in {"false_positive", "redact_training", "quarantine_training"}:
        raise ValueError("Invalid privacy decision")
    near = json.loads((root / "near-duplicate-review.json").read_text(encoding="utf-8"))
    privacy = json.loads((root / "privacy-review.json").read_text(encoding="utf-8"))
    audit = read_jsonl(root / "annotation-review.jsonl")
    result = {"reviewer": reviewer, "reviewed_at": reviewed_at,
        "source_manifest_sha256": verification["source_manifest_sha256"], "provenance": provenance,
        "near_duplicates": {f"N{i:02}": {"decision": near_decision, "reason": provenance}
                            for i in range(1, len(near) + 1)},
        "privacy": {f"P{i:02}": {"decision": privacy_decision, "reason": provenance}
                    for i in range(1, len(privacy) + 1)},
        "annotations": {f"A{i:02}": {"decision": "retain", "reason": provenance,
                        "reviewed_labels": row["proposed_labels"]}
                        for i, row in enumerate(audit, 1)}}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"source_manifest_sha256": verification["source_manifest_sha256"],
            "review_decisions_sha256": sha256(output.read_bytes()),
            "annotation_count": len(audit), "near_duplicate_count": len(near), "privacy_count": len(privacy)}


def finalize_review(root: Path, decisions: Path, output: Path) -> dict:
    root, decisions, output = Path(root), Path(decisions), Path(output)
    if output.exists():
        raise ValueError("Review output already exists; select a new version")
    taxonomy = load_taxonomy()
    verification = verify_dataset(root, taxonomy)
    decision_bytes = decisions.read_bytes()
    plan = json.loads(decision_bytes)
    if not isinstance(plan, dict):
        raise ValueError("Review decisions must be an object")
    if not isinstance(plan.get("reviewer"), str) or not plan["reviewer"].strip():
        raise ValueError("Reviewer identity is required")
    if not isinstance(plan.get("reviewed_at"), str):
        raise ValueError("Review timestamp is required")
    try:
        datetime.fromisoformat(plan["reviewed_at"].replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("Invalid review timestamp") from exc
    if plan.get("source_manifest_sha256") != verification["source_manifest_sha256"]:
        raise ValueError("Review source manifest hash mismatch")

    near = json.loads((root / "near-duplicate-review.json").read_text(encoding="utf-8"))
    privacy = json.loads((root / "privacy-review.json").read_text(encoding="utf-8"))
    audit = read_jsonl(root / "annotation-review.jsonl")
    near_decisions = _decisions(plan.get("near_duplicates"), len(near), "N",
                                {"same_source", "independent", "uncertain"})
    privacy_decisions = _decisions(plan.get("privacy"), len(privacy), "P",
                                   {"false_positive", "redact_training", "quarantine_training"})
    annotation_decisions = _decisions(plan.get("annotations"), len(audit), "A", {"retain", "correct"})

    source_manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    with zipfile.ZipFile(source_manifest["source_archive"]) as archive:
        source_train = [json.loads(line) for line in archive.read("train.jsonl").decode("utf-8-sig").splitlines()]
    train = read_jsonl(root / "train.jsonl")
    lineage = read_jsonl(root / "lineage.jsonl")
    train_lineage = lineage[:len(train)]
    line_to_index = {row["source_line"]: index for index, row in enumerate(train_lineage)}
    quarantine: dict[int, tuple[str, str, str]] = {}
    change_log: list[dict] = []
    false_positives: set[tuple[int, str]] = set()
    replacements: dict[int, tuple[str, str, str]] = {}
    corrections: dict[int, tuple[str, str]] = {}

    for number, (candidate, decision) in enumerate(zip(near, near_decisions), 1):
        if decision["decision"] in {"same_source", "uncertain"}:
            for line in candidate["training_source_lines"]:
                if line in line_to_index:
                    quarantine[line] = (f"N{number:02}", decision["decision"], decision["reason"])
    for number, (candidate, decision) in enumerate(zip(privacy, privacy_decisions), 1):
        if candidate["split"] != "train":
            if decision["decision"] != "false_positive":
                raise ValueError("Holdout privacy changes require a separate evaluation version")
            continue
        line = candidate["source_line"]
        if line not in line_to_index:
            raise ValueError("Privacy candidate lacks a retained training row")
        text = train[line_to_index[line]]["text"]
        if text != source_train[line - 1]["text"]:
            raise ValueError("Privacy candidate source identity mismatch")
        action = decision["decision"]
        if action == "false_positive":
            false_positives.add((line, sha256(text.encode())))
        elif action == "quarantine_training":
            quarantine[line] = (f"P{number:02}", action, decision["reason"])
        else:
            redacted = redact_pii(text)
            if redacted == text or contains_pii(redacted):
                raise ValueError("Privacy redaction did not remove the candidate")
            replacements[line] = (redacted, f"P{number:02}", decision["reason"])
    for number, (candidate, decision) in enumerate(zip(audit, annotation_decisions), 1):
        reviewed = validate_labels(decision.get("reviewed_labels"), taxonomy)
        if decision["decision"] == "retain" and set(reviewed) != set(candidate["proposed_labels"]):
            raise ValueError("Retain decision differs from proposed labels")
        if candidate["source_split"] in {"val", "test"} and set(reviewed) != set(candidate["proposed_labels"]):
            raise ValueError("Holdout relabeling requires a separate evaluation version")
        if candidate["source_split"] == "train" and decision["decision"] == "correct":
            line = candidate["source_line"]
            if line not in line_to_index:
                raise ValueError("Annotation candidate lacks retained training row")
            train[line_to_index[line]] = {**train[line_to_index[line]], "labels": reviewed}
            corrections[line] = (f"A{number:02}", decision["reason"])

    reviewed_train, reviewed_lineage = [], []
    for row, trace in zip(train, train_lineage):
        line = trace["source_line"]
        before = source_train[line - 1]["text"]
        before_hash = sha256(json.dumps(source_train[line - 1], ensure_ascii=False).encode())
        if line in quarantine:
            candidate_id, action, reason = quarantine[line]
            change_log.append({"source_line": line, "record_id": trace["record_id"],
                "before_hash": before_hash, "after_hash": None, "candidate_id": candidate_id,
                "reason": reason, "decision": action})
            continue
        after = replacements[line][0] if line in replacements else row["text"]
        if contains_pii(after) and (line, sha256(after.encode())) not in false_positives:
            raise ValueError(f"Unreviewed privacy candidate in training source line {line}")
        updated = {"text": after, "labels": row["labels"]}
        validate_labels(updated["labels"], taxonomy)
        if updated != source_train[line - 1]:
            candidate_id, reason = (replacements[line][1:] if line in replacements
                                    else corrections[line])
            change_log.append({"source_line": line, "record_id": trace["record_id"],
                "before_hash": before_hash,
                "after_hash": sha256(json.dumps(updated, ensure_ascii=False).encode()),
                "candidate_id": candidate_id, "reason": reason,
                "decision": "redact_training" if line in replacements else "correct"})
        reviewed_train.append(updated)
        reviewed_lineage.append(trace)
    keys = {}
    for row in reviewed_train:
        key = normalized(row["text"])
        if key in keys:
            raise ValueError("New normalized training duplicate after review")
        keys[key] = row["labels"]
    for split in ("val", "test"):
        if keys.keys() & {normalized(row["text"]) for row in read_jsonl(root / f"{split}.jsonl")}:
            raise ValueError("New cross-split duplicate after review")
    train_bytes = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in reviewed_train).encode()
    trace_bytes = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in reviewed_lineage + lineage[len(train):]).encode()
    original_cautions = [item for item in source_manifest["cautions"] if "尚未审核" not in item]
    original_cautions.append("A34/A35保留用户确认的保修维修单标签；质量问题边界建议未被采纳。")
    manifest = {**source_manifest, "status": "reviewed", "ready_for_training": True,
        "reviewer": plan["reviewer"], "reviewed_at": plan["reviewed_at"],
        "source_manifest_sha256": verification["source_manifest_sha256"],
        "review_decisions_sha256": sha256(decision_bytes),
        "counts": {**source_manifest["counts"], "train": _count(reviewed_train, taxonomy.labels,
                  source_manifest["counts"]["train"]["input_rows"])},
        "quarantined_training_rows": len(train) - len(reviewed_train),
        "training_changes": len(change_log), "cautions": original_cautions,
        "output_sha256": {**source_manifest["output_sha256"], "train": sha256(train_bytes)}}
    output.mkdir(parents=True, exist_ok=False)
    (output / "train.jsonl").write_bytes(train_bytes)
    (output / "lineage.jsonl").write_bytes(trace_bytes)
    for name in ("val.jsonl", "test.jsonl", "near-duplicate-review.json",
                 "privacy-review.json", "annotation-review.jsonl"):
        shutil.copyfile(root / name, output / name)
    (output / "review-changes.json").write_text(json.dumps(change_log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
