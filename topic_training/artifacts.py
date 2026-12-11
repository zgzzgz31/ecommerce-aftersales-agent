"""Completion evidence consumed by downstream evaluation and packaging."""

import json
import hashlib
from pathlib import Path
import shutil

from app.topics.taxonomy import load_taxonomy


def write_training_completion(best_dir: Path, evidence: dict) -> Path:
    """Write a trained marker only after a completed run and saved best model."""
    if evidence.get("training_completed") is not True:
        raise ValueError("Training must be completed before writing completion evidence")
    required = (
        "base_model", "model_revision", "taxonomy_version", "taxonomy_sha256",
        "label_order", "dataset_manifest_sha256", "review_decisions_sha256",
        "train_sha256", "val_sha256", "parameter_count", "trainable_parameter_count",
        "versions", "max_length", "best_checkpoint", "best_macro_f1",
        "completed_epochs", "peak_gpu_memory_bytes", "elapsed_seconds",
    )
    if any(key not in evidence or evidence[key] is None for key in required):
        raise ValueError("Training completion evidence is incomplete")
    best_dir = Path(best_dir)
    if not (best_dir / "config.json").is_file():
        raise ValueError("Best model weights/config were not saved")
    if not any((best_dir / name).is_file() for name in ("model.safetensors", "pytorch_model.bin")):
        raise ValueError("Best model weights were not saved")
    path = best_dir / "training_completion.json"
    path.write_text(json.dumps({"trained": True, **evidence}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


_INFERENCE_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json",
                    "model.safetensors", "taxonomy.json", "thresholds.json")


def validate_artifact_files(artifact_dir: Path, manifest: dict) -> None:
    """Check every inference input and its semantic mapping before promotion/use."""
    artifact_dir = Path(artifact_dir)
    hashes = manifest.get("inference_file_sha256")
    if not isinstance(hashes, dict) or set(hashes) != set(_INFERENCE_FILES):
        raise ValueError("Inference file hash inventory is incomplete")
    if any(_sha256((artifact_dir / name).read_bytes()) != hashes[name]
           for name in _INFERENCE_FILES):
        raise ValueError("Inference file hash mismatch")
    taxonomy = load_taxonomy()
    if (_sha256((artifact_dir / "taxonomy.json").read_bytes()) != taxonomy.sha256
            or manifest.get("taxonomy_sha256") != taxonomy.sha256
            or manifest.get("taxonomy_version") != taxonomy.version):
        raise ValueError("Artifact taxonomy mismatch")
    config = json.loads((artifact_dir / "config.json").read_bytes())
    if (config.get("problem_type") != "multi_label_classification"
            or config.get("id2label") != {str(i): label for i, label in enumerate(taxonomy.labels)}
            or config.get("label2id") != {label: i for i, label in enumerate(taxonomy.labels)}):
        raise ValueError("Model label mapping mismatch")
    thresholds = json.loads((artifact_dir / "thresholds.json").read_bytes())
    if (thresholds.get("split") != "val" or thresholds.get("threshold") != manifest.get("threshold")
            or thresholds.get("selected", {}).get("threshold") != manifest.get("threshold")
            or thresholds.get("weights_sha256") != manifest.get("weights_sha256")
            or thresholds.get("taxonomy_sha256") != taxonomy.sha256
            or thresholds.get("dataset_manifest_sha256") != manifest.get("dataset_manifest_sha256")
            or manifest.get("threshold_source") != "validation"):
        raise ValueError("Artifact threshold evidence mismatch")
    if (hashes["model.safetensors"] != manifest.get("weights_sha256")
            or manifest.get("model_id") != f"ch10-topic-{hashes['model.safetensors'][:16]}"):
        raise ValueError("Artifact weight identity mismatch")


def export_artifact(best_dir: Path, threshold_report: Path,
                    review_manifest: Path, output_dir: Path) -> Path:
    """Package a trained, hash-bound local candidate without approving pending reviews."""
    best_dir, threshold_report = Path(best_dir), Path(threshold_report)
    review_manifest, output_dir = Path(review_manifest), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Artifact output already exists: {output_dir}")
    taxonomy = load_taxonomy()
    completion = json.loads((best_dir / "training_completion.json").read_bytes())
    if completion.get("trained") is not True or completion.get("training_completed") is not True:
        raise ValueError("Model training was not completed")
    if (completion.get("taxonomy_sha256") != taxonomy.sha256
            or completion.get("taxonomy_version") != taxonomy.version
            or completion.get("label_order") != list(taxonomy.labels)):
        raise ValueError("Training taxonomy identity mismatch")
    required_files = _INFERENCE_FILES[:4]
    if any(not (best_dir / name).is_file() for name in required_files):
        raise ValueError("Best model/tokenizer files are incomplete")
    weights_hash = _sha256((best_dir / "model.safetensors").read_bytes())
    validation_raw = threshold_report.read_bytes()
    validation = json.loads(validation_raw)
    if (validation.get("split") != "val" or validation.get("sample_count") != 161
            or validation.get("val_sha256") != completion["val_sha256"]
            or validation.get("weights_sha256") != weights_hash
            or validation.get("taxonomy_sha256") != taxonomy.sha256
            or validation.get("dataset_manifest_sha256") != completion["dataset_manifest_sha256"]
            or validation.get("threshold") != validation.get("selected", {}).get("threshold")):
        raise ValueError("Validation threshold evidence mismatch")
    threshold = validation["threshold"]
    report_path = threshold_report.parent / "test-report.json"
    test_raw = report_path.read_bytes()
    report = json.loads(test_raw)
    if (report.get("split") != "test" or report.get("sample_count") != 161
            or report.get("weights_sha256") != weights_hash
            or report.get("threshold") != threshold
            or report.get("validation_thresholds_sha256") != _sha256(validation_raw)
            or report.get("dataset_manifest_sha256") != completion["dataset_manifest_sha256"]
            or report.get("taxonomy_sha256") != taxonomy.sha256):
        raise ValueError("Frozen test report mismatch")
    review = json.loads(review_manifest.read_bytes())
    if (review.get("status") not in ("pending", "complete")
            or review.get("test_report_sha256") != _sha256(test_raw)
            or review.get("weights_sha256") != weights_hash
            or review.get("threshold") != threshold
            or review.get("test_errors_sha256") != _sha256(
                (review_manifest.parent / "test-errors.jsonl").read_bytes())):
        raise ValueError("Test error review manifest mismatch")
    if review["status"] == "pending" and review.get("reviewed_count") != 0:
        raise ValueError("Pending review cannot contain completed decisions")
    if review["status"] == "complete":
        reviewed = review_manifest.parent / "test-errors-reviewed.jsonl"
        if (review.get("reviewed_count") != review.get("error_count")
                or review.get("reviewed_errors_sha256") != _sha256(reviewed.read_bytes())
                or not review.get("confirmation_sha256")):
            raise ValueError("Completed review evidence mismatch")
    output_dir.mkdir(parents=True)
    for name in required_files:
        shutil.copyfile(best_dir / name, output_dir / name)
    taxonomy_path = Path(__file__).resolve().parents[1] / "configs/ch10/topic-taxonomy.json"
    shutil.copyfile(taxonomy_path, output_dir / "taxonomy.json")
    (output_dir / "thresholds.json").write_bytes(validation_raw)
    manifest = {
        "model_id": f"ch10-topic-{weights_hash[:16]}",
        "base_model": completion["base_model"],
        "base_revision": completion["model_revision"],
        "taxonomy_version": taxonomy.version,
        "taxonomy_sha256": taxonomy.sha256,
        "dataset_manifest_sha256": completion["dataset_manifest_sha256"],
        "review_decisions_sha256": completion["review_decisions_sha256"],
        "threshold": threshold, "threshold_source": "validation",
        "training_versions": completion["versions"],
        "trainable_parameter_count": completion["trainable_parameter_count"],
        "weights_sha256": weights_hash, "trained": True,
        "test_report_sha256": _sha256(test_raw),
        "test_error_review_status": review["status"],
        "artifact_status": "human_reviewed_candidate" if review["status"] == "complete" else "local_development_candidate",
        "production_ready": False,
        "review_manifest_sha256": _sha256(review_manifest.read_bytes()),
    }
    if review["status"] == "complete":
        manifest["review_confirmation_sha256"] = review["confirmation_sha256"]
        unseen_path = review_manifest.parent / "unseen-review-status.json"
        unseen = json.loads(unseen_path.read_bytes())
        if (unseen.get("status") != "complete"
                or unseen.get("confirmation_sha256") != review["confirmation_sha256"]
                or unseen.get("challenge_report_sha256") != _sha256(
                    (review_manifest.parent / "unseen-challenge-report.json").read_bytes())):
            raise ValueError("Completed unseen review evidence mismatch")
        manifest["unseen_review_status"] = "complete"
        manifest["unseen_challenge_report_sha256"] = unseen["challenge_report_sha256"]
    manifest["inference_file_sha256"] = {
        name: _sha256((output_dir / name).read_bytes()) for name in _INFERENCE_FILES}
    validate_artifact_files(output_dir, manifest)
    (output_dir / "artifact-manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output_dir


def finalize_artifact_review(artifact_dir: Path, evaluation_dir: Path,
                             confirmation_path: Path) -> Path:
    """Update only health metadata after the exact user-reviewed evidence exists."""
    artifact_dir, evaluation_dir, confirmation_path = map(
        Path, (artifact_dir, evaluation_dir, confirmation_path))
    manifest_path = artifact_dir / "artifact-manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    validate_artifact_files(artifact_dir, manifest)
    if (manifest.get("artifact_status") != "local_development_candidate"
            or manifest.get("test_error_review_status") != "pending"
            or manifest.get("production_ready") is not False
            or manifest.get("weights_sha256") != _sha256((artifact_dir / "model.safetensors").read_bytes())
            or manifest.get("test_report_sha256") != _sha256((evaluation_dir / "test-report.json").read_bytes())):
        raise ValueError("Candidate artifact identity/status mismatch")
    review_path = evaluation_dir / "test-error-review.json"
    review = json.loads(review_path.read_bytes())
    unseen = json.loads((evaluation_dir / "unseen-review-status.json").read_bytes())
    confirmation_hash = _sha256(confirmation_path.read_bytes())
    if (review.get("status") != "complete" or unseen.get("status") != "complete"
            or review.get("confirmation_sha256") != confirmation_hash
            or unseen.get("confirmation_sha256") != confirmation_hash
            or review.get("weights_sha256") != manifest["weights_sha256"]
            or review.get("threshold") != manifest["threshold"]
            or review.get("test_report_sha256") != manifest["test_report_sha256"]
            or review.get("reviewed_count") != review.get("error_count")
            or review.get("reviewed_errors_sha256") != _sha256(
                (evaluation_dir / "test-errors-reviewed.jsonl").read_bytes())
            or unseen.get("reviewed_challenge_sha256") != _sha256(
                (evaluation_dir / "unseen-reviewed.jsonl").read_bytes())
            or unseen.get("challenge_report_sha256") != _sha256(
                (evaluation_dir / "unseen-challenge-report.json").read_bytes())):
        raise ValueError("Human review evidence mismatch")
    manifest.update({"test_error_review_status": "complete", "unseen_review_status": "complete",
                     "artifact_status": "human_reviewed_candidate", "production_ready": False,
                     "review_manifest_sha256": _sha256(review_path.read_bytes()),
                     "review_confirmation_sha256": confirmation_hash,
                     "unseen_challenge_report_sha256": unseen["challenge_report_sha256"]})
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return artifact_dir


def validate_readiness_evidence(manifest: dict, candidate_manifest_sha256: str,
                                evidence: dict) -> None:
    """Check the same model-bound gate outcomes at promotion and runtime load."""
    if (evidence.get("artifact_manifest_sha256") != candidate_manifest_sha256
            or evidence.get("model_id") != manifest["model_id"]
            or evidence.get("weights_sha256") != manifest["weights_sha256"]
            or evidence.get("review_confirmation_sha256") != manifest["review_confirmation_sha256"]):
        raise ValueError("Readiness evidence is not bound to this reviewed artifact")
    for gate, status in (("runtime_verification", "passed"),
                         ("deployment_verification", "passed"), ("code_review", "approved")):
        item = evidence.get(gate)
        if (not isinstance(item, dict) or item.get("status") != status
                or not isinstance(item.get("path"), str)
                or not isinstance(item.get("sha256"), str)
                or _sha256(Path(item["path"]).read_bytes()) != item["sha256"]):
            raise ValueError(f"Missing or invalid {gate} evidence")
        outcome = json.loads(Path(item["path"]).read_bytes())
        if (outcome.get("schema_version") != 1
                or outcome.get("model_id") != manifest["model_id"]
                or outcome.get("weights_sha256") != manifest["weights_sha256"]
                or outcome.get("artifact_manifest_sha256") != candidate_manifest_sha256
                or outcome.get("threshold") != manifest["threshold"]
                or outcome.get("test_report_sha256") != manifest["test_report_sha256"]
                or outcome.get("status") != status):
            raise ValueError(f"{gate} outcome is not bound to this model")
        if gate == "runtime_verification" and (outcome.get("sample_count", 0) < 1
                or outcome.get("finite_logits") is not True
                or outcome.get("label_order") != list(load_taxonomy().labels)):
            raise ValueError("Runtime verification outcome is incomplete")
        if gate == "deployment_verification" and (outcome.get("health_check_passed") is not True
                or outcome.get("worker_gate_passed") is not True):
            raise ValueError("Deployment verification outcome is incomplete")
        if gate == "code_review" and (outcome.get("findings_closed") is not True
                or not outcome.get("reviewed_commit")):
            raise ValueError("Code review outcome is incomplete")


def promote_artifact(artifact_dir: Path, readiness_path: Path) -> Path:
    """Mark readiness only after explicit, file-backed integration approvals."""
    artifact_dir, readiness_path = Path(artifact_dir), Path(readiness_path)
    manifest_path = artifact_dir / "artifact-manifest.json"
    manifest_raw = manifest_path.read_bytes()
    manifest = json.loads(manifest_raw)
    validate_artifact_files(artifact_dir, manifest)
    evidence_raw = readiness_path.read_bytes()
    evidence = json.loads(evidence_raw)
    if (manifest.get("artifact_status") != "human_reviewed_candidate"
            or manifest.get("test_error_review_status") != "complete"
            or manifest.get("unseen_review_status") != "complete"
            or manifest.get("production_ready") is not False
            or manifest.get("weights_sha256") != _sha256((artifact_dir / "model.safetensors").read_bytes())):
        raise ValueError("Artifact has not completed human review")
    candidate_sha256 = _sha256(manifest_raw)
    validate_readiness_evidence(manifest, candidate_sha256, evidence)
    receipt_path = artifact_dir / "readiness-evidence.json"
    if receipt_path.exists():
        raise ValueError("Artifact already has a readiness receipt")
    receipt_path.write_bytes(evidence_raw)
    manifest.update({"artifact_status": "approved_for_activation", "production_ready": True,
                     "readiness_evidence_sha256": _sha256(evidence_raw),
                     "candidate_manifest_sha256": candidate_sha256})
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return artifact_dir


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export")
    export.add_argument("--model", type=Path, required=True)
    export.add_argument("--evaluation", type=Path, required=True)
    export.add_argument("--output", type=Path, required=True)
    finalize = commands.add_parser("finalize-review")
    finalize.add_argument("--artifact", type=Path, required=True)
    finalize.add_argument("--evaluation", type=Path, required=True)
    finalize.add_argument("--confirmation", type=Path, required=True)
    promote = commands.add_parser("promote")
    promote.add_argument("--artifact", type=Path, required=True)
    promote.add_argument("--readiness", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "export":
        print(export_artifact(args.model, args.evaluation / "validation-thresholds.json",
                              args.evaluation / "test-error-review.json", args.output), flush=True)
    elif args.command == "finalize-review":
        print(finalize_artifact_review(args.artifact, args.evaluation, args.confirmation), flush=True)
    elif args.command == "promote":
        print(promote_artifact(args.artifact, args.readiness), flush=True)


if __name__ == "__main__":
    main()
