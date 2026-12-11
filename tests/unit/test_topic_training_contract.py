"""Contracts that guard reviewed data and model completion boundaries."""

import hashlib
import json

import pytest

from app.topics.taxonomy import load_taxonomy


def _reviewed_root(tmp_path, *, ready=True):
    taxonomy = load_taxonomy()
    root = tmp_path / "reviewed"
    root.mkdir()
    row = {"text": "synthetic order question", "labels": [taxonomy.labels[0], taxonomy.labels[2]]}
    hashes = {}
    for split in ("train", "val"):
        raw = (json.dumps(row, ensure_ascii=False) + "\n").encode()
        (root / f"{split}.jsonl").write_bytes(raw)
        hashes[split] = hashlib.sha256(raw).hexdigest()
    manifest = {
        "status": "reviewed", "ready_for_training": ready,
        "taxonomy_version": taxonomy.version, "taxonomy_sha256": taxonomy.sha256,
        "review_decisions_sha256": "a" * 64,
        "output_sha256": hashes,
        "counts": {split: {"output_rows": 1} for split in hashes},
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    config = {
        "label_order": list(taxonomy.labels),
        "taxonomy_sha256": taxonomy.sha256,
        "dataset_manifest_sha256": hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest(),
        "review_decisions_sha256": "a" * 64,
    }
    return root, config, taxonomy


def test_rejects_unreviewed_dataset_before_training(tmp_path):
    from topic_training.train import read_training_records

    root, config, taxonomy = _reviewed_root(tmp_path, ready=False)
    with pytest.raises(ValueError, match="ready"):
        read_training_records(root, config, taxonomy)


def test_rejects_taxonomy_or_manifest_hash_drift(tmp_path):
    from topic_training.train import read_training_records

    root, config, taxonomy = _reviewed_root(tmp_path)
    config["label_order"] = list(reversed(config["label_order"]))
    with pytest.raises(ValueError, match="label_order"):
        read_training_records(root, config, taxonomy)
    config["label_order"] = list(taxonomy.labels)
    config["dataset_manifest_sha256"] = "b" * 64
    with pytest.raises(ValueError, match="manifest"):
        read_training_records(root, config, taxonomy)


def test_reads_only_train_and_val_and_validates_hashes(tmp_path):
    from topic_training.train import read_training_records

    root, config, taxonomy = _reviewed_root(tmp_path)
    (root / "test.jsonl").mkdir()
    train, val, identity = read_training_records(root, config, taxonomy)
    assert len(train) == len(val) == 1
    assert identity["dataset_manifest_sha256"] == config["dataset_manifest_sha256"]
    (root / "val.jsonl").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="val hash"):
        read_training_records(root, config, taxonomy)


def test_training_uses_the_bytes_that_passed_hash_validation(tmp_path, monkeypatch):
    from pathlib import Path
    from topic_training.train import read_training_records

    root, config, taxonomy = _reviewed_root(tmp_path)
    original_read = Path.read_bytes

    def replace_after_read(path):
        raw = original_read(path)
        if path == root / "train.jsonl":
            replacement = {"text": "changed after hash check", "labels": [taxonomy.labels[1]]}
            path.write_text(json.dumps(replacement) + "\n", encoding="utf-8")
        return raw

    monkeypatch.setattr(Path, "read_bytes", replace_after_read)
    train, _, _ = read_training_records(root, config, taxonomy)
    assert train == [{"text": "synthetic order question", "labels": [taxonomy.labels[0], taxonomy.labels[2]]}]


def test_tokenize_and_collate_keep_multihot_float32():
    torch = pytest.importorskip("torch")
    from topic_training.train import tokenize_records, MultiHotCollator

    class Tokenizer:
        def __call__(self, text, *, truncation=False, max_length=None):
            ids = list(range(len(text.split()) + 2))
            return {"input_ids": ids[:max_length] if truncation else ids}

        def pad(self, rows, *, padding, return_tensors):
            width = max(len(row["input_ids"]) for row in rows)
            return {"input_ids": torch.tensor(
                [row["input_ids"] + [0] * (width - len(row["input_ids"])) for row in rows],
                dtype=torch.long,
            )}

    taxonomy = load_taxonomy()
    tokenizer = Tokenizer()
    rows, truncation = tokenize_records(
        [{"text": "synthetic " * 100, "labels": [taxonomy.labels[0], taxonomy.labels[2]]}],
        tokenizer, taxonomy, max_length=12, split="train",
    )
    batch = MultiHotCollator(tokenizer)(rows)
    assert batch["labels"].dtype == torch.float32
    assert batch["labels"].shape == (1, len(taxonomy.labels))
    assert batch["labels"][0, :3].tolist() == [1.0, 0.0, 1.0]
    assert truncation["count"] == 1
    assert "synthetic" not in json.dumps(truncation)


def test_completion_requires_real_finished_evidence(tmp_path):
    from topic_training.artifacts import write_training_completion

    best = tmp_path / "best"
    best.mkdir()
    with pytest.raises(ValueError, match="completed"):
        write_training_completion(best, {"training_completed": False})
    assert not (best / "training_completion.json").exists()
