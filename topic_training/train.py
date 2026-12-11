"""Train the reviewed Ch10 topic classifier on the fixed local HFL snapshot."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

from app.topics.taxonomy import Taxonomy, encode_labels, load_taxonomy
from topic_training.data import load_records_bytes
from topic_training.metrics import multilabel_metrics
from topic_training.preflight import MODEL_ID, package_versions
from topic_training.artifacts import write_training_completion


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def read_training_records(root: Path, config: dict, taxonomy: Taxonomy) -> tuple[list[dict], list[dict], dict]:
    """Validate the reviewed derivative without opening the frozen test split."""
    root = Path(root)
    raw_manifest = (root / "manifest.json").read_bytes()
    if _sha256(raw_manifest) != config.get("dataset_manifest_sha256"):
        raise ValueError("Reviewed dataset manifest hash mismatch")
    manifest = json.loads(raw_manifest)
    if manifest.get("status") != "reviewed" or manifest.get("ready_for_training") is not True:
        raise ValueError("Reviewed dataset is not ready for training")
    if config.get("label_order") != list(taxonomy.labels):
        raise ValueError("Training label_order differs from taxonomy")
    if (config.get("taxonomy_version") not in (None, taxonomy.version)
            or config.get("taxonomy_sha256") != taxonomy.sha256
            or manifest.get("taxonomy_version") != taxonomy.version
            or manifest.get("taxonomy_sha256") != taxonomy.sha256):
        raise ValueError("Taxonomy identity mismatch")
    if manifest.get("review_decisions_sha256") != config.get("review_decisions_sha256"):
        raise ValueError("Review decisions hash mismatch")
    records = {}
    hashes = {}
    for split in ("train", "val"):
        path = root / f"{split}.jsonl"
        raw = path.read_bytes()
        hashes[split] = _sha256(raw)
        if hashes[split] != manifest.get("output_sha256", {}).get(split):
            raise ValueError(f"Reviewed {split} hash mismatch")
        records[split] = load_records_bytes(raw, path.name, taxonomy)
        expected = manifest.get("counts", {}).get(split, {}).get("output_rows")
        if len(records[split]) != expected:
            raise ValueError(f"Reviewed {split} row count mismatch")
        expected_labels = manifest["counts"][split].get("positive_labels")
        if expected_labels is not None:
            actual = Counter(label for row in records[split] for label in row["labels"])
            if {label: actual[label] for label in taxonomy.labels} != expected_labels:
                raise ValueError(f"Reviewed {split} label count mismatch")
    identity = {
        "dataset_manifest_sha256": _sha256(raw_manifest),
        "review_decisions_sha256": manifest["review_decisions_sha256"],
        "train_sha256": hashes["train"], "val_sha256": hashes["val"],
    }
    return records["train"], records["val"], identity


def tokenize_records(records: list[dict], tokenizer, taxonomy: Taxonomy, *, max_length: int, split: str):
    rows, truncated = [], []
    for line, row in enumerate(records, 1):
        tokens = tokenizer(row["text"], truncation=False)
        length = len(tokens["input_ids"])
        if length > max_length:
            truncated.append({"split": split, "line": line, "text_sha256": _sha256(row["text"].encode()),
                              "token_count": length, "removed_tokens": length - max_length})
        encoded = tokenizer(row["text"], truncation=True, max_length=max_length)
        encoded["labels"] = encode_labels(row["labels"], taxonomy)
        rows.append(encoded)
    return rows, {"count": len(truncated), "source_rows": truncated}


class MultiHotCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        import torch

        inputs = [{key: value for key, value in feature.items() if key != "labels"} for feature in features]
        batch = self.tokenizer.pad(inputs, padding=True, return_tensors="pt")
        batch["labels"] = torch.tensor([feature["labels"] for feature in features], dtype=torch.float32)
        return batch


def _metric_fn(taxonomy: Taxonomy):
    def compute_metrics(prediction):
        import numpy as np

        logits = prediction.predictions
        if isinstance(logits, tuple):
            logits = logits[0]
        truth = np.asarray(prediction.label_ids, dtype=np.float32).astype(int).tolist()
        probabilities = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(logits), -80, 80)))
        guessed = (probabilities >= 0.5).astype(int).tolist()
        result = multilabel_metrics(truth, guessed, taxonomy)
        return {key: result[key] for key in ("macro_f1", "micro_f1", "subset_accuracy")}

    return compute_metrics


def _load_model(snapshot: Path, taxonomy: Taxonomy):
    from transformers import AutoModelForSequenceClassification

    return AutoModelForSequenceClassification.from_pretrained(
        snapshot, num_labels=len(taxonomy.labels), problem_type="multi_label_classification",
        id2label={index: label for index, label in enumerate(taxonomy.labels)},
        label2id={label: index for index, label in enumerate(taxonomy.labels)},
        trust_remote_code=False, local_files_only=True,
    )


def _smoke(model, samples, collator, *, batch_size: int):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for full-parameter training")
    count = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    if count != trainable:
        raise RuntimeError("Model has frozen parameters")
    model.to("cuda").train()
    torch.cuda.reset_peak_memory_stats(0)
    try:
        for step in range(2):
            batch = {key: value.to("cuda") for key, value in collator(samples[step * batch_size:(step + 1) * batch_size]).items()}
            loss = model(**batch).loss
            if not torch.isfinite(loss).item():
                raise RuntimeError("Smoke loss is nonfinite")
            loss.backward()
            base_grads = [p.grad for p in model.base_model.parameters() if p.grad is not None]
            head_grads = [p.grad for name, p in model.named_parameters() if "classifier" in name and p.grad is not None]
            if not base_grads or not head_grads or not all(torch.isfinite(grad).all().item() for grad in base_grads + head_grads):
                raise RuntimeError("Backbone/head gradient is missing or nonfinite")
            model.zero_grad(set_to_none=True)
        return {"batches": 2, "batch_size": batch_size, "parameter_count": count,
                "trainable_parameter_count": trainable,
                "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(0)}
    finally:
        model.zero_grad(set_to_none=True)


def train_model(config_path: Path, dataset_root: Path, output_dir: Path) -> Path:
    import torch
    from transformers import AutoTokenizer, EarlyStoppingCallback, Trainer, TrainingArguments, set_seed

    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    taxonomy = load_taxonomy()
    train, val, identity = read_training_records(dataset_root, config, taxonomy)
    if config.get("model_id") != MODEL_ID or config.get("model_revision") != Path(config["model_snapshot"]).name:
        raise ValueError("Fixed HFL model identity mismatch")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for full-parameter training")
    snapshot = Path(config["model_snapshot"])
    if not snapshot.is_dir():
        raise FileNotFoundError(snapshot)
    set_seed(config["seed"])
    tokenizer = AutoTokenizer.from_pretrained(snapshot, trust_remote_code=False, local_files_only=True)
    train_data, train_trunc = tokenize_records(train, tokenizer, taxonomy, max_length=config["max_length"], split="train")
    val_data, val_trunc = tokenize_records(val, tokenizer, taxonomy, max_length=config["max_length"], split="val")
    collator = MultiHotCollator(tokenizer)
    model = _load_model(snapshot, taxonomy)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    batch_size = config["batch_size"]
    adjustments = []
    while True:
        try:
            smoke = _smoke(model, train_data, collator, batch_size=batch_size)
            break
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            next_size = batch_size // 2
            adjustments.append({"from_batch_size": batch_size, "to_batch_size": next_size,
                                "reason": "CUDA out of memory during two-batch smoke"})
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            batch_size = next_size
    accumulation = config["batch_size"] * config["gradient_accumulation_steps"] // batch_size
    runtime = {**config, **identity, "batch_size": batch_size,
               "gradient_accumulation_steps": accumulation,
               "effective_batch_size": batch_size * accumulation,
               "bf16": torch.cuda.is_bf16_supported(), "smoke": smoke,
               "batch_adjustments": adjustments, "versions": package_versions()}
    (output_dir / "training_config.json").write_text(json.dumps(runtime, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output_dir / "truncation_report.json").write_text(json.dumps({"train": train_trunc, "val": val_trunc}, indent=2) + "\n", encoding="utf-8")
    args = TrainingArguments(
        output_dir=str(output_dir), learning_rate=config["learning_rate"],
        per_device_train_batch_size=batch_size, per_device_eval_batch_size=config["eval_batch_size"],
        gradient_accumulation_steps=accumulation, num_train_epochs=config["max_epochs"],
        weight_decay=config["weight_decay"], warmup_ratio=config["warmup_ratio"],
        seed=config["seed"], data_seed=config["seed"], eval_strategy="epoch", save_strategy="epoch",
        logging_strategy="epoch", load_best_model_at_end=True, metric_for_best_model=config["metric"],
        greater_is_better=True, save_total_limit=config["save_total_limit"], gradient_checkpointing=True,
        bf16=runtime["bf16"], dataloader_num_workers=config["dataloader_num_workers"], report_to=[],
        use_cpu=False,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_data, eval_dataset=val_data,
                      processing_class=tokenizer, data_collator=collator,
                      compute_metrics=_metric_fn(taxonomy),
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=config["patience"])])
    torch.cuda.reset_peak_memory_stats(0)
    trainer.train()
    if trainer.state.best_model_checkpoint is None or trainer.state.best_metric is None:
        raise RuntimeError("Training finished without a best validation checkpoint")
    trainer.state.save_to_json(str(output_dir / "trainer_state.json"))
    best = output_dir / "best"
    trainer.save_model(str(best))
    tokenizer.save_pretrained(str(best))
    evidence = {
        "training_completed": True, "base_model": config["model_id"],
        "model_revision": config["model_revision"], "taxonomy_version": taxonomy.version,
        "taxonomy_sha256": taxonomy.sha256, "label_order": list(taxonomy.labels),
        **identity, "parameter_count": smoke["parameter_count"],
        "trainable_parameter_count": smoke["trainable_parameter_count"],
        "versions": runtime["versions"], "max_length": config["max_length"],
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_macro_f1": trainer.state.best_metric,
        "completed_epochs": trainer.state.epoch,
        "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated(0),
        "elapsed_seconds": round(time.monotonic() - start, 3),
        "early_stopped": trainer.state.epoch < config["max_epochs"],
        "effective_batch_size": runtime["effective_batch_size"],
    }
    write_training_completion(best, evidence)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(train_model(args.config, args.dataset, args.output), flush=True)


if __name__ == "__main__":
    main()
