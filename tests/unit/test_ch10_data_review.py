import json
import shutil
from pathlib import Path

import pytest

from app.topics.taxonomy import load_taxonomy
from topic_training.data import load_records, verify_dataset
from topic_training.review import finalize_review


DATASET = Path(__file__).resolve().parents[2] / ".data/ch10/dataset-v1"
pytestmark = pytest.mark.skipif(not DATASET.exists(), reason="prepared Ch10 artifact unavailable")


def copy_dataset(tmp_path):
    target = tmp_path / "dataset-v1"
    shutil.copytree(DATASET, target)
    return target


def test_verify_rejects_changed_train_bytes(tmp_path):
    dataset = copy_dataset(tmp_path)
    row = json.loads((dataset / "train.jsonl").read_text(encoding="utf-8").splitlines()[0])
    row["labels"] = ["not-a-topic"]
    lines = (dataset / "train.jsonl").read_text(encoding="utf-8").splitlines()
    lines[0] = json.dumps(row, ensure_ascii=False)
    (dataset / "train.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        verify_dataset(dataset, load_taxonomy())


def test_load_records_rejects_duplicate_and_unknown_labels(tmp_path):
    path = tmp_path / "records.jsonl"
    for labels in (["运费", "运费"], ["no-such-label"]):
        path.write_text(json.dumps({"text": "运费谁付", "labels": labels}, ensure_ascii=False) + "\n", encoding="utf-8")
        with pytest.raises(ValueError):
            load_records(path, load_taxonomy())


def test_review_requires_complete_decisions_and_preserves_holdouts(tmp_path):
    dataset = copy_dataset(tmp_path)
    decisions = tmp_path / "decisions.json"
    decisions.write_text(json.dumps({"reviewer": "user", "reviewed_at": "2026-11-13T01:40:17Z",
        "source_manifest_sha256": "b375bfc1c48a7b360901cf0784b47c3e17754d7574ab1b2dcc2450436b07ff5a",
        "near_duplicates": {}, "privacy": {}, "annotations": {}}), encoding="utf-8")
    with pytest.raises(ValueError, match="coverage"):
        finalize_review(dataset, decisions, tmp_path / "reviewed")
    assert not (tmp_path / "reviewed").exists()


def test_confirmed_review_quarantines_only_training_rows(tmp_path):
    dataset = copy_dataset(tmp_path)
    decisions = tmp_path / "decisions.json"
    annotations = [json.loads(line) for line in (dataset / "annotation-review.jsonl").read_text(encoding="utf-8").splitlines()]
    near = json.loads((dataset / "near-duplicate-review.json").read_text(encoding="utf-8"))
    privacy = json.loads((dataset / "privacy-review.json").read_text(encoding="utf-8"))
    payload = {"reviewer": "user", "reviewed_at": "2026-11-13T01:40:17Z",
        "source_manifest_sha256": "b375bfc1c48a7b360901cf0784b47c3e17754d7574ab1b2dcc2450436b07ff5a",
        "provenance": "User reply: 正确",
        "near_duplicates": {f"N{i:02}": {"decision": "uncertain", "reason": "User confirmed training-side isolation; lineage unknown"} for i, _ in enumerate(near, 1)},
        "privacy": {f"P{i:02}": {"decision": "false_positive", "reason": "User confirmed false positive"} for i, _ in enumerate(privacy, 1)},
        "annotations": {f"A{i:02}": {"decision": "retain", "reason": "User confirmed proposed label", "reviewed_labels": row["proposed_labels"]} for i, row in enumerate(annotations, 1)}}
    decisions.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    output = tmp_path / "reviewed"
    result = finalize_review(dataset, decisions, output)
    assert result["ready_for_training"] is True
    assert result["counts"]["train"]["output_rows"] == 2587
    for split in ("val", "test"):
        assert (output / f"{split}.jsonl").read_bytes() == (dataset / f"{split}.jsonl").read_bytes()
    assert (output / "train.jsonl").read_bytes() != (dataset / "train.jsonl").read_bytes()
    changes = json.loads((output / "review-changes.json").read_text(encoding="utf-8"))
    assert {change["candidate_id"] for change in changes} == {"N01", "N02", "N03", "N04", "N05"}
    assert all(change["before_hash"] and change["after_hash"] is None for change in changes)


def test_verify_rejects_privacy_candidate_repointing(tmp_path):
    dataset = copy_dataset(tmp_path)
    path = dataset / "privacy-review.json"
    candidates = json.loads(path.read_text(encoding="utf-8"))
    candidates[0]["source_line"] = 1
    path.write_text(json.dumps(candidates, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="Privacy candidate"):
        verify_dataset(dataset, load_taxonomy())
