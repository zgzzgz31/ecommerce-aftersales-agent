"""Freeze a validation threshold, score the held-out test once, and export reviews."""

from __future__ import annotations

import argparse
from collections import Counter
from difflib import SequenceMatcher
import hashlib
import json
import math
from pathlib import Path
import re
import zipfile

from app.topics.taxonomy import decode_logits, encode_labels, load_taxonomy, validate_labels
from scripts.prepare_ch10_dataset import normalized
from topic_training.data import load_records_bytes, read_jsonl_bytes
from topic_training.metrics import multilabel_metrics, select_threshold


def _hash(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _confirmed_rows(raw: bytes, *, heading: str, pattern: str,
                    expected_count: int, answer: str | None = None) -> list[tuple[str, ...]]:
    content = raw.decode("utf-8")
    if answer is not None and content.splitlines().count(answer) != 1:
        raise ValueError("Exact user confirmation is missing")
    section = content.split(heading + "\n", 1)
    if len(section) != 2:
        raise ValueError("Human review section is missing")
    lines = section[1].split("\n## ", 1)[0].splitlines()
    rows = []
    for line in lines:
        if line.startswith("- "):
            match = re.fullmatch(pattern, line)
            if match is None:
                raise ValueError("Human review row format is invalid")
            rows.append(match.groups())
    if len(rows) != expected_count or len({row[0] for row in rows}) != expected_count:
        raise ValueError("Human review row count/IDs mismatch")
    return rows


def _labels_from_review(raw: str, taxonomy) -> list[str]:
    return validate_labels(raw.split("、"), taxonomy)


def _completion(model_dir: Path, taxonomy) -> tuple[dict, str]:
    evidence = json.loads((model_dir / "training_completion.json").read_bytes())
    if evidence.get("trained") is not True or evidence.get("training_completed") is not True:
        raise ValueError("Model training was not completed")
    if (evidence.get("taxonomy_sha256") != taxonomy.sha256
            or evidence.get("taxonomy_version") != taxonomy.version
            or evidence.get("label_order") != list(taxonomy.labels)):
        raise ValueError("Model taxonomy identity mismatch")
    if evidence.get("parameter_count") != evidence.get("trainable_parameter_count"):
        raise ValueError("Model was not fully trainable")
    return evidence, _hash((model_dir / "model.safetensors").read_bytes())


def _read_split(split_file: Path, evidence: dict, taxonomy) -> tuple[list[dict], dict]:
    if split_file.name not in ("val.jsonl", "test.jsonl"):
        raise ValueError("Only reviewed validation/test split files are accepted")
    split = split_file.stem
    root = split_file.parent
    manifest_raw = (root / "manifest.json").read_bytes()
    if _hash(manifest_raw) != evidence["dataset_manifest_sha256"]:
        raise ValueError("Dataset manifest hash mismatch")
    manifest = json.loads(manifest_raw)
    if (manifest.get("status") != "reviewed" or manifest.get("ready_for_training") is not True
            or manifest.get("review_decisions_sha256") != evidence["review_decisions_sha256"]
            or manifest.get("taxonomy_sha256") != taxonomy.sha256):
        raise ValueError("Dataset review/taxonomy identity mismatch")
    raw = split_file.read_bytes()
    split_hash = _hash(raw)
    if (split_hash != manifest["output_sha256"][split]
            or (split == "val" and split_hash != evidence["val_sha256"])):
        raise ValueError(f"Reviewed {split} hash mismatch")
    rows = load_records_bytes(raw, split_file.name, taxonomy)
    if len(rows) != manifest["counts"][split]["output_rows"]:
        raise ValueError(f"Reviewed {split} row count mismatch")
    support = Counter(label for row in rows for label in row["labels"])
    if {label: support[label] for label in taxonomy.labels} != manifest["counts"][split]["positive_labels"]:
        raise ValueError(f"Reviewed {split} support mismatch")
    return rows, {"split": split, "split_sha256": split_hash,
                  "dataset_manifest_sha256": _hash(manifest_raw)}


def _load_runtime(model_dir: Path):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True, trust_remote_code=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    return tokenizer, model, device


def _infer(texts: list[str], tokenizer, model, device: str, max_length: int) -> tuple[list[list[float]], list[bool]]:
    import torch

    logits, truncated = [], []
    for start in range(0, len(texts), 16):
        batch_text = texts[start:start + 16]
        lengths = [len(tokenizer(text, truncation=False)["input_ids"]) for text in batch_text]
        truncated.extend(length > max_length for length in lengths)
        batch = tokenizer(batch_text, truncation=True, max_length=max_length,
                          padding=True, return_tensors="pt")
        with torch.inference_mode():
            output = model(**{key: value.to(device) for key, value in batch.items()}).logits
        logits.extend(output.float().cpu().tolist())
    return logits, truncated


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1 + exp_value)


def _score(rows: list[dict], logits: list[list[float]], truncated: list[bool],
           threshold: float, taxonomy, identity: dict, weights_sha256: str) -> dict:
    decoded, fallback_count = decode_logits(logits, threshold, taxonomy)
    truth = [[int(v) for v in encode_labels(row["labels"], taxonomy)] for row in rows]
    predicted = [[int(label in labels) for label in taxonomy.labels] for labels in decoded]
    metrics = multilabel_metrics(truth, predicted, taxonomy)
    per_label = metrics["per_label"]
    for entry in per_label.values():
        entry["confusion_matrix"] = [[entry["tn"], entry["fp"]],
                                     [entry["fn"], entry["tp"]]]
    samples = []
    for index, (row, values, selected, was_truncated) in enumerate(
            zip(rows, logits, decoded, truncated), 1):
        samples.append({"line": index, "text": row["text"],
                        "text_sha256": _hash(row["text"].encode()),
                        "true_labels": validate_labels(row["labels"], taxonomy),
                        "predicted_labels": selected,
                        "probabilities": {label: _sigmoid(value) for label, value in zip(taxonomy.labels, values)},
                        "fallback": not any(_sigmoid(value) >= threshold for value in values),
                        "truncated": was_truncated})
    return {"split": identity["split"], "split_sha256": identity["split_sha256"],
            "dataset_manifest_sha256": identity["dataset_manifest_sha256"],
            "weights_sha256": weights_sha256, "taxonomy_version": taxonomy.version,
            "taxonomy_sha256": taxonomy.sha256, "label_order": list(taxonomy.labels),
            "threshold": threshold, "threshold_source": "validation",
            "fallback_count": fallback_count, "truncated_count": sum(truncated),
            **metrics, "samples": samples}


def evaluate_model(model_dir: Path, split_file: Path, threshold: float) -> dict:
    """Score an approved split with a supplied frozen threshold."""
    model_dir, split_file = Path(model_dir), Path(split_file)
    taxonomy = load_taxonomy()
    evidence, weights_hash = _completion(model_dir, taxonomy)
    rows, identity = _read_split(split_file, evidence, taxonomy)
    tokenizer, model, device = _load_runtime(model_dir)
    logits, truncated = _infer([row["text"] for row in rows], tokenizer, model,
                               device, evidence["max_length"])
    return _score(rows, logits, truncated, threshold, taxonomy, identity, weights_hash)


def _plot_matrices(report: dict, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    fig, axes = plt.subplots(4, 5, figsize=(16, 12), layout="constrained")
    labels = report["label_order"]
    chinese_font = Path("C:/Windows/Fonts/simsun.ttc")
    title_font = FontProperties(fname=str(chinese_font)) if chinese_font.is_file() else None
    for index, ax in enumerate(axes.flat):
        if index >= len(labels):
            ax.axis("off")
            continue
        matrix = report["per_label"][labels[index]]["confusion_matrix"]
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=report["sample_count"])
        title = f"{index + 1}. {labels[index]}" if title_font else str(index + 1)
        ax.set_title(title, fontsize=10, fontproperties=title_font)
        ax.set_xticks([0, 1], ["pred 0", "pred 1"])
        ax.set_yticks([0, 1], ["true 0", "true 1"])
        for row in range(2):
            for col in range(2):
                ax.text(col, row, str(matrix[row][col]), ha="center", va="center",
                        color="white" if matrix[row][col] > report["sample_count"] / 2 else "black")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def _write_error_review_markdown(report: dict, output: Path, *, reviewed: bool = False) -> None:
    status = "complete" if reviewed else "pending"
    lines = [f"# Frozen test errors: human review {status}", "",
             f"Model weights SHA256: `{report['weights_sha256']}`  ",
             f"Test SHA256: `{report['split_sha256']}`  ",
             f"Frozen threshold: `{report['threshold']}`", "",
             "Human review retains original labels as model errors. Frozen test report is unchanged."
             if reviewed else "Each row needs an independent human label decision. Do not alter the frozen test report.", ""]
    errors = [row for row in report["samples"]
              if set(row["true_labels"]) != set(row["predicted_labels"])]
    for row in errors:
        relevant = set(row["true_labels"]) | set(row["predicted_labels"])
        scores = ", ".join(f"{label}={row['probabilities'][label]:.4f}"
                           for label in report["label_order"] if label in relevant)
        lines.extend([f"## Test line {row['line']}", "", row["text"], "",
                      f"- Frozen labels: {', '.join(row['true_labels'])}",
                      f"- Model labels: {', '.join(row['predicted_labels'])}",
                      f"- Relevant probabilities: {scores}",
                      f"- Human reviewed labels: {', '.join(row['true_labels']) if reviewed else 'pending'}", ""])
    output.write_text("\n".join(lines), encoding="utf-8")


def _unseen_review(root: Path, dataset: Path, output: Path, taxonomy) -> dict:
    source = root / ".data/ch10/unseen-review.jsonl"
    raw = source.read_bytes()
    challenge = read_jsonl_bytes(raw, source.name)
    corpus = []
    for split in ("train", "val", "test"):
        rows = read_jsonl_bytes((dataset / f"{split}.jsonl").read_bytes(), f"{split}.jsonl")
        corpus.extend(("reviewed_derivative", split, line, normalized(row["text"]))
                      for line, row in enumerate(rows, 1))
    manifest = json.loads((dataset / "manifest.json").read_bytes())
    archive_raw = Path(manifest["source_archive"]).read_bytes()
    if _hash(archive_raw) != manifest["source_sha256"]:
        raise ValueError("Original challenge comparison source hash mismatch")
    with zipfile.ZipFile(manifest["source_archive"]) as archive:
        for split in ("train", "val", "test"):
            rows = read_jsonl_bytes(archive.read(f"{split}.jsonl"), f"original/{split}.jsonl")
            corpus.extend(("original_zip", split, line, normalized(row["text"]))
                          for line, row in enumerate(rows, 1))
    checks = []
    for row in challenge:
        validate_labels(row["proposed_labels"], taxonomy)
        if row.get("review_status") != "pending" or row.get("reviewed_labels") is not None:
            raise ValueError("Unseen challenge requires human label review")
        key = normalized(row["text"])
        closest = max(corpus, key=lambda item: SequenceMatcher(None, key, item[3]).ratio())
        ratio = SequenceMatcher(None, key, closest[3]).ratio()
        checks.append({"id": row["id"], "max_similarity": round(ratio, 6),
                       "exact_normalized_overlap": key == closest[3],
                       "closest_corpus": closest[0], "closest_source_split": closest[1],
                       "closest_source_line": closest[2],
                       "near_duplicate_at_0_92": ratio >= 0.92})
    report = {"status": "pending_human_labels", "source_sha256": _hash(raw),
              "source_path": str(source), "count": len(challenge),
              "comparison_record_count": len(corpus),
              "original_archive_sha256": _hash(archive_raw),
              "scope": "synthetic challenge probes; some products are outside MewHelp pet domain; no accuracy before human label confirmation",
              "checks": checks}
    _write_json(output / "unseen-review-check.json", report)
    return report


def _real_pool_review(root: Path, output: Path, tokenizer, model, device: str,
                      evidence: dict, taxonomy, threshold: float, weights_hash: str) -> dict:
    source = root / ".data/ch10/low-confidence-pool-suggestions-v1.jsonl"
    raw = source.read_bytes()
    expected = "8f593c5d4b6c7b5696c976878ffb1860353aa1e677fa5e92fd6b3cae7cc4ec0f"
    confirmation = root / ".superpowers/sdd/2026-11-13-ch10-topic-classifier/real-pool-human-confirmation.md"
    confirmation_raw = confirmation.read_bytes()
    if (_hash(raw) != expected or _hash(confirmation_raw) !=
            "acc1b7282e0a9a0e3787c4db2a2b0257cf2437e75604695181add3d121e2ed20"):
        raise ValueError("Human-confirmed real-pool evidence mismatch")
    rows = read_jsonl_bytes(raw, source.name)
    if len(rows) != 10 or len({row["raw_hash"] for row in rows}) != 7:
        raise ValueError("Real-pool reviewed record count mismatch")
    confirmations = _confirmed_rows(
        confirmation_raw, heading="Confirmed labels by shown phrase:",
        pattern=r"- (R\d{2}) (.+?)(?: \((\d+)records\))? → (.+)",
        answer="> 已逐条核对，以上标签全部正确", expected_count=7)
    by_text = {text: (identifier, int(count or 1), _labels_from_review(labels, taxonomy))
               for identifier, text, count, labels in confirmations}
    if len(by_text) != 7 or set(by_text) != {row["text"] for row in rows}:
        raise ValueError("Real-pool confirmed question identity mismatch")
    counts = Counter(row["text"] for row in rows)
    if any(counts[text] != expected_count for text, (_, expected_count, _) in by_text.items()):
        raise ValueError("Real-pool confirmed duplicate count mismatch")
    records = []
    for row in rows:
        if row.get("origin") != "unknown" or row.get("original_labels") is not None:
            raise ValueError("Unexpected real-pool provenance")
        confirmed_labels = by_text[row["text"]][2]
        if validate_labels(row["suggested_labels"], taxonomy) != confirmed_labels:
            raise ValueError("Real-pool suggested/confirmed labels differ")
        records.append({"text": row["text"], "labels": confirmed_labels})
    logits, truncated = _infer([row["text"] for row in records], tokenizer, model, device,
                               evidence["max_length"])
    identity = {"split": "real_pool_human_confirmed", "split_sha256": _hash(raw),
                "dataset_manifest_sha256": evidence["dataset_manifest_sha256"]}
    weighted = _score(records, logits, truncated, threshold, taxonomy, identity, weights_hash)
    unique_indexes = list(dict.fromkeys(row["raw_hash"] for row in rows))
    selected = [next(i for i, row in enumerate(rows) if row["raw_hash"] == key) for key in unique_indexes]
    unique = _score([records[i] for i in selected], [logits[i] for i in selected],
                    [truncated[i] for i in selected], threshold, taxonomy, identity, weights_hash)
    report = {"status": "human_confirmed_labels", "source_sha256": _hash(raw),
              "confirmation_sha256": _hash(confirmation_raw),
              "confirmed_rows": [{"id": identifier, "text": text, "count": by_text[text][1],
                                  "labels": by_text[text][2],
                                  "raw_hash": next(row["raw_hash"] for row in rows if row["text"] == text)}
                                 for identifier, text, _, _ in confirmations],
              "scope": "3 represented labels; separate from uploaded test; unknown source origin",
              "record_weighted": weighted, "unique_questions": unique}
    _write_json(output / "real-domain-review.json", report)
    return report


def run_evaluation(model_dir: Path, dataset: Path, output: Path) -> Path:
    model_dir, dataset, output = Path(model_dir), Path(dataset), Path(output)
    if output.exists():
        raise FileExistsError(f"Evaluation output already exists: {output}")
    taxonomy = load_taxonomy()
    evidence, weights_hash = _completion(model_dir, taxonomy)
    val_rows, val_identity = _read_split(dataset / "val.jsonl", evidence, taxonomy)
    tokenizer, model, device = _load_runtime(model_dir)
    val_logits, val_truncated = _infer([row["text"] for row in val_rows], tokenizer,
                                        model, device, evidence["max_length"])
    if len(val_rows) != 161:
        raise ValueError("Expected all 161 validation records")
    selection = select_threshold(val_logits,
        [[int(v) for v in encode_labels(row["labels"], taxonomy)] for row in val_rows], taxonomy)
    threshold = selection["threshold"]
    validation = {**selection, "split": "val", "val_sha256": val_identity["split_sha256"],
                  "sample_count": len(val_rows), "truncated_count": sum(val_truncated),
                  "weights_sha256": weights_hash, "taxonomy_sha256": taxonomy.sha256,
                  "dataset_manifest_sha256": val_identity["dataset_manifest_sha256"]}
    output.mkdir(parents=True)
    _write_json(output / "validation-thresholds.json", validation)
    test_rows, test_identity = _read_split(dataset / "test.jsonl", evidence, taxonomy)
    if len(test_rows) != 161:
        raise ValueError("Expected all 161 frozen test records")
    test_logits, test_truncated = _infer([row["text"] for row in test_rows], tokenizer,
                                          model, device, evidence["max_length"])
    report = _score(test_rows, test_logits, test_truncated, threshold, taxonomy,
                    test_identity, weights_hash)
    report["validation_thresholds_sha256"] = _hash((output / "validation-thresholds.json").read_bytes())
    _write_json(output / "test-report.json", report)
    errors = [{**row, "review_status": "pending", "reviewed_labels": None}
              for row in report["samples"] if set(row["true_labels"]) != set(row["predicted_labels"])]
    (output / "test-errors.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in errors), encoding="utf-8")
    _write_error_review_markdown(report, output / "test-error-review.md")
    _write_json(output / "test-error-review.json", {
        "status": "pending", "reviewed_count": 0, "error_count": len(errors),
        "test_errors_sha256": _hash((output / "test-errors.jsonl").read_bytes()),
        "test_report_sha256": _hash((output / "test-report.json").read_bytes()),
        "weights_sha256": weights_hash, "threshold": threshold})
    try:
        _plot_matrices(report, output / "test-confusion-matrices.png")
        plot_status = {"status": "created", "sha256": _hash((output / "test-confusion-matrices.png").read_bytes())}
    except Exception as exc:
        plot_status = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
    _write_json(output / "plot-status.json", plot_status)
    root = Path(__file__).resolve().parents[1]
    _real_pool_review(root, output, tokenizer, model, device, evidence, taxonomy,
                      threshold, weights_hash)
    _unseen_review(root, dataset, output, taxonomy)
    return output


def finalize_human_reviews(model_dir: Path, evaluation: Path, confirmation_path: Path) -> Path:
    """Bind actual user decisions to frozen errors and score confirmed challenges."""
    model_dir, evaluation, confirmation_path = map(Path, (model_dir, evaluation, confirmation_path))
    taxonomy = load_taxonomy()
    evidence, weights_hash = _completion(model_dir, taxonomy)
    confirmation_raw = confirmation_path.read_bytes()
    confirmation_hash = _hash(confirmation_raw)
    if confirmation_hash != "8957b93608557c821505d81be6d8aa29236997e0caf0a2b1281e6163d58c5c6e":
        raise ValueError("Actual human confirmation hash mismatch")
    confirmed_errors = _confirmed_rows(
        confirmation_raw, heading="## Seven frozen test mismatches",
        pattern=r"- E(\d+) original(.+); model(.+)\.",
        expected_count=7)
    confirmed_challenges = _confirmed_rows(
        confirmation_raw, heading="## Six unseen challenge labels",
        pattern=r"- (U\d{2}) (.+) → (.+)",
        expected_count=6)
    test_raw = (evaluation / "test-report.json").read_bytes()
    test_report = json.loads(test_raw)
    error_raw = (evaluation / "test-errors.jsonl").read_bytes()
    errors = read_jsonl_bytes(error_raw, "test-errors.jsonl")
    pending = json.loads((evaluation / "test-error-review.json").read_bytes())
    if (pending.get("status") != "pending" or pending.get("error_count") != len(errors)
            or pending.get("test_errors_sha256") != _hash(error_raw)
            or pending.get("test_report_sha256") != _hash(test_raw)
            or pending.get("weights_sha256") != weights_hash
            or test_report.get("threshold") != pending.get("threshold")):
        raise ValueError("Frozen error review evidence mismatch")
    report_errors = [row for row in test_report["samples"]
                     if set(row["true_labels"]) != set(row["predicted_labels"])]
    if len(report_errors) != len(errors) or any(
            {key: error[key] for key in ("line", "text", "text_sha256", "true_labels", "predicted_labels", "probabilities")}
            != {key: source[key] for key in ("line", "text", "text_sha256", "true_labels", "predicted_labels", "probabilities")}
            for error, source in zip(errors, report_errors)):
        raise ValueError("Error rows differ from frozen test report")
    by_error = {int(line): (_labels_from_review(original, taxonomy),
                            _labels_from_review(predicted, taxonomy))
                for line, original, predicted in confirmed_errors}
    if set(by_error) != {error["line"] for error in errors}:
        raise ValueError("Human-confirmed error IDs differ from frozen errors")
    reviewed_errors = []
    for error in errors:
        if (_hash(error["text"].encode()) != error["text_sha256"]
                or by_error[error["line"]] !=
                (validate_labels(error["true_labels"], taxonomy),
                 validate_labels(error["predicted_labels"], taxonomy))):
            raise ValueError(f"Human confirmation does not cover error line {error['line']}")
        reviewed_errors.append({"line": error["line"], "text": error["text"],
                                "text_sha256": error["text_sha256"],
                                "decision": "model_error", "reviewed_labels": error["true_labels"],
                                "reviewer": "user", "confirmation_sha256": confirmation_hash,
                                "test_report_sha256": _hash(test_raw),
                                "test_errors_sha256": _hash(error_raw)})
    root = Path(__file__).resolve().parents[1]
    challenge_path = root / ".data/ch10/unseen-review.jsonl"
    challenge_raw = challenge_path.read_bytes()
    challenge = read_jsonl_bytes(challenge_raw, challenge_path.name)
    audit = json.loads((evaluation / "unseen-review-check.json").read_bytes())
    if (audit.get("source_sha256") != _hash(challenge_raw)
            or len(audit.get("checks", [])) != len(challenge)
            or any(row["near_duplicate_at_0_92"] or row["exact_normalized_overlap"]
                   for row in audit["checks"])):
        raise ValueError("Unseen challenge source audit mismatch")
    by_challenge = {identifier: (text, _labels_from_review(labels, taxonomy))
                    for identifier, text, labels in confirmed_challenges}
    if set(by_challenge) != {row["id"] for row in challenge}:
        raise ValueError("Human-confirmed challenge IDs differ from source")
    reviewed_challenge = []
    for row in challenge:
        if (by_challenge[row["id"]] != (row["text"], validate_labels(row["proposed_labels"], taxonomy))
                or row.get("review_status") != "pending"):
            raise ValueError(f"Human confirmation does not cover challenge {row['id']}")
        reviewed_challenge.append({"id": row["id"], "text": row["text"],
                                   "labels": validate_labels(row["proposed_labels"], taxonomy),
                                   "review_status": "confirmed", "reviewer": "user",
                                   "confirmation_sha256": confirmation_hash,
                                   "challenge_proposals_sha256": _hash(challenge_raw)})
    tokenizer, model, device = _load_runtime(model_dir)
    logits, truncated = _infer([row["text"] for row in reviewed_challenge], tokenizer,
                               model, device, evidence["max_length"])
    challenge_report = _score(reviewed_challenge, logits, truncated, test_report["threshold"],
                              taxonomy, {"split": "unseen_human_confirmed",
                              "split_sha256": _hash(challenge_raw),
                              "dataset_manifest_sha256": evidence["dataset_manifest_sha256"]},
                              weights_hash)
    challenge_report.update({"review_status": "confirmed", "reviewer": "user",
                             "confirmation_sha256": confirmation_hash,
                             "challenge_proposals_sha256": _hash(challenge_raw),
                             "challenge_audit_sha256": _hash((evaluation / "unseen-review-check.json").read_bytes()),
                             "scope": audit["scope"]})
    target_paths = [evaluation / name for name in ("test-errors-reviewed.jsonl",
                    "unseen-reviewed.jsonl", "unseen-challenge-report.json")]
    if any(path.exists() for path in target_paths):
        raise FileExistsError("Human review finalization already exists")
    target_paths[0].write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                                       for row in reviewed_errors), encoding="utf-8")
    target_paths[1].write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                                       for row in reviewed_challenge), encoding="utf-8")
    _write_json(target_paths[2], challenge_report)
    _write_json(evaluation / "test-error-review.json", {
        "status": "complete", "reviewer": "user", "decision": "retain_original_labels_model_error",
        "reviewed_count": len(reviewed_errors), "error_count": len(errors),
        "test_errors_sha256": _hash(error_raw), "test_report_sha256": _hash(test_raw),
        "reviewed_errors_sha256": _hash(target_paths[0].read_bytes()),
        "confirmation_sha256": confirmation_hash,
        "weights_sha256": weights_hash, "threshold": test_report["threshold"]})
    _write_json(evaluation / "unseen-review-status.json", {
        "status": "complete", "reviewer": "user", "reviewed_count": len(challenge),
        "challenge_proposals_sha256": _hash(challenge_raw),
        "reviewed_challenge_sha256": _hash(target_paths[1].read_bytes()),
        "challenge_report_sha256": _hash(target_paths[2].read_bytes()),
        "confirmation_sha256": confirmation_hash})
    _write_error_review_markdown(test_report, evaluation / "test-error-review.md", reviewed=True)
    return evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--finalize-confirmation", type=Path)
    args = parser.parse_args()
    if args.finalize_confirmation:
        print(finalize_human_reviews(args.model, args.output, args.finalize_confirmation), flush=True)
    else:
        print(run_evaluation(args.model, args.dataset, args.output), flush=True)


if __name__ == "__main__":
    main()
