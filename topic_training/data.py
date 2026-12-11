"""Validate prepared Ch10 data before any training derivative is built."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import zipfile

from app.topics.taxonomy import Taxonomy, validate_labels
from app.knowledge.privacy import contains_pii, redact_pii
from scripts.prepare_ch10_dataset import normalized


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_jsonl_bytes(raw: bytes, name: str) -> list[dict]:
    rows = []
    for number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            raise ValueError(f"Blank JSONL row at {name}:{number}")
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at {name}:{number}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Non-object JSONL row at {name}:{number}")
        rows.append(row)
    return rows


def read_jsonl(path: Path) -> list[dict]:
    return read_jsonl_bytes(path.read_bytes(), path.name)


def load_records_bytes(raw: bytes, name: str, taxonomy: Taxonomy) -> list[dict]:
    rows = read_jsonl_bytes(raw, name)
    for number, row in enumerate(rows, 1):
        if set(row) != {"text", "labels"} or not isinstance(row["text"], str) or not row["text"].strip():
            raise ValueError(f"Invalid record shape at {name}:{number}")
        try:
            validate_labels(row["labels"], taxonomy)
        except ValueError as exc:
            raise ValueError(f"Invalid labels at {name}:{number}") from exc
    return rows


def load_records(path: Path, taxonomy: Taxonomy) -> list[dict]:
    return load_records_bytes(path.read_bytes(), path.name, taxonomy)


def _source_rows(raw: bytes, split: str, taxonomy: Taxonomy) -> list[dict]:
    rows = []
    for number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if (not isinstance(row, dict) or set(row) != {"text", "labels"}
                or not isinstance(row["text"], str) or not row["text"].strip()):
            raise ValueError(f"Invalid source record at {split}:{number}")
        validate_labels(row["labels"], taxonomy)
        rows.append({**row, "source_line": number,
                     "record_id": sha256(f"{split}:{number}:{row['text']}".encode())})
    return rows


def _unique_keys(rows: list[dict], split: str) -> set[str]:
    seen = {}
    for row in rows:
        key = normalized(row["text"])
        if key in seen:
            if set(seen[key]) != set(row["labels"]):
                raise ValueError(f"Conflicting normalized labels in {split}")
            raise ValueError(f"Duplicate normalized text in {split}")
        seen[key] = row["labels"]
    return set(seen)


def verify_dataset(root: Path, taxonomy: Taxonomy) -> dict:
    """Check hashes, lineage, source bytes, review candidates and record contracts."""
    root = Path(root)
    manifest_bytes = (root / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get("taxonomy_version") != taxonomy.version or manifest.get("taxonomy_sha256") != taxonomy.sha256:
        raise ValueError("Taxonomy identity mismatch")
    if manifest.get("status") != "prepared_pending_human_review" or manifest.get("ready_for_training") is not False:
        raise ValueError("Expected an unreviewed prepared dataset")
    source = Path(manifest["source_archive"])
    if sha256(source.read_bytes()) != manifest.get("source_sha256"):
        raise ValueError("Source archive hash mismatch")
    raw, original = {}, {}
    with zipfile.ZipFile(source) as archive:
        if set(archive.namelist()) != {f"{split}.jsonl" for split in ("train", "val", "test")}:
            raise ValueError("Unexpected source archive members")
        for split in ("train", "val", "test"):
            raw[split] = archive.read(f"{split}.jsonl")
            original[split] = _source_rows(raw[split], split, taxonomy)
    current = {split: load_records(root / f"{split}.jsonl", taxonomy)
               for split in ("train", "val", "test")}
    for split, rows in current.items():
        if sha256((root / f"{split}.jsonl").read_bytes()) != manifest["output_sha256"].get(split):
            raise ValueError(f"Output hash mismatch: {split}")
        counts = manifest["counts"][split]
        if len(rows) != counts["output_rows"] or len(original[split]) != counts["input_rows"]:
            raise ValueError(f"Count mismatch: {split}")
        frequency = Counter(label for row in rows for label in row["labels"])
        if {label: frequency[label] for label in taxonomy.labels} != counts["positive_labels"]:
            raise ValueError(f"Label count mismatch: {split}")
    for split in ("val", "test"):
        if (root / f"{split}.jsonl").read_bytes() != raw[split]:
            raise ValueError(f"Frozen holdout differs from source: {split}")
    removed = manifest["removed_training_duplicates"]
    removed_lines = {entry["source_line"] for entry in removed}
    if len(removed_lines) != len(removed) or any(entry["reason"] != "same_normalized_training_text_and_labels" for entry in removed):
        raise ValueError("Invalid duplicate removal manifest")
    kept = [row for row in original["train"] if row["source_line"] not in removed_lines]
    if [{key: row[key] for key in ("text", "labels")} for row in kept] != current["train"]:
        raise ValueError("Training rows differ from source lineage")
    for entry in removed:
        removed_row = original["train"][entry["source_line"] - 1]
        kept_row = original["train"][entry["retained_source_line"] - 1]
        if (entry["record_id"] != removed_row["record_id"]
                or normalized(removed_row["text"]) != normalized(kept_row["text"])
                or set(removed_row["labels"]) != set(kept_row["labels"])):
            raise ValueError("Duplicate removal is not traceable")
    keys = {split: _unique_keys(rows, split) for split, rows in current.items()}
    if any(keys[left] & keys[right] for left, right in (("train", "val"), ("train", "test"), ("val", "test"))):
        raise ValueError("Cross-split normalized overlap")
    lineage = read_jsonl(root / "lineage.jsonl")
    expected_lineage = [{"record_id": row["record_id"], "source_split": split,
                         "source_line": row["source_line"]}
                        for split in ("train", "val", "test")
                        for row in (kept if split == "train" else original[split])]
    if lineage != expected_lineage:
        raise ValueError("Lineage mismatch")
    near = json.loads((root / "near-duplicate-review.json").read_text(encoding="utf-8"))
    privacy = json.loads((root / "privacy-review.json").read_text(encoding="utf-8"))
    audit = read_jsonl(root / "annotation-review.jsonl")
    if (len(near) != manifest["near_duplicate_candidates"]
            or len(privacy) != manifest["privacy_review_candidates"]
            or len(audit) != manifest["human_audit_rows"]):
        raise ValueError("Review candidate count mismatch")
    for row in near:
        split, line = row["evaluation_split"], row["evaluation_source_line"]
        original_row = original[split][line - 1]
        if (row["evaluation_text"] != original_row["text"]
                or row["evaluation_labels"] != original_row["labels"]
                or any(original["train"][n - 1]["text"] != row["training_text"]
                       for n in row["training_source_lines"])):
            raise ValueError("Near-duplicate candidate identity mismatch")
    for row in privacy:
        split, line = row["split"], row["source_line"]
        if (split not in original or not isinstance(line, int)
                or not 1 <= line <= len(original[split])):
            raise ValueError("Privacy candidate identity mismatch")
        original_text = original[split][line - 1]["text"]
        if not contains_pii(original_text) or row["redacted_preview"] != redact_pii(original_text):
            raise ValueError("Privacy candidate source identity mismatch")
    for row in audit:
        split, line = row["source_split"], row["source_line"]
        source_row = original[split][line - 1]
        if (row["record_id"] != source_row["record_id"] or row["text"] != source_row["text"]
                or row["proposed_labels"] != source_row["labels"]):
            raise ValueError("Annotation candidate identity mismatch")
    return {"status": "verified_pending_human_review", "ready_for_training": False,
            "source_manifest_sha256": sha256(manifest_bytes),
            "source_sha256": manifest["source_sha256"],
            "taxonomy_sha256": taxonomy.sha256,
            "counts": {split: len(rows) for split, rows in current.items()},
            "removed_training_duplicates": len(removed),
            "near_duplicate_candidates": len(near),
            "privacy_review_candidates": len(privacy), "human_audit_rows": len(audit)}
