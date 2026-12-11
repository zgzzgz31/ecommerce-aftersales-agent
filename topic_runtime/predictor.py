"""Hash-bound local model loader and CPU inference."""

import hashlib
import json
import math
from pathlib import Path
import threading

from app.topics.taxonomy import decode_logits, load_taxonomy
from topic_training.artifacts import validate_artifact_files, validate_readiness_evidence


class ArtifactError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def inspect_artifact(artifact_dir: Path) -> dict:
    """Reject incomplete, untrained or unbound files before importing ML libraries."""
    path = Path(artifact_dir)
    names = ("artifact-manifest.json", "config.json", "tokenizer.json",
             "tokenizer_config.json", "model.safetensors", "taxonomy.json",
             "thresholds.json")
    if any(not (path / name).is_file() for name in names):
        raise ArtifactError("MODEL_FILES_MISSING")
    try:
        manifest = json.loads((path / "artifact-manifest.json").read_bytes())
        if not isinstance(manifest, dict) or manifest.get("trained") is not True:
            raise ValueError("Artifact has no completed training evidence")
        validate_artifact_files(path, manifest)
        status = manifest.get("artifact_status")
        ready = manifest.get("production_ready")
        if (status == "human_reviewed_candidate" and ready is False):
            return manifest
        if status != "approved_for_activation" or ready is not True:
            raise ValueError("Artifact status is invalid")
        receipt_raw = (path / "readiness-evidence.json").read_bytes()
        if _sha256(receipt_raw) != manifest.get("readiness_evidence_sha256"):
            raise ValueError("Readiness receipt hash mismatch")
        validate_readiness_evidence(
            manifest, manifest["candidate_manifest_sha256"], json.loads(receipt_raw))
        return manifest
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ArtifactError("ARTIFACT_INVALID") from exc


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1 / (1 + math.exp(-value))
    exp_value = math.exp(value)
    return exp_value / (1 + exp_value)


def _sha256(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


class TopicPredictor:
    def __init__(self, artifact_dir, device: str = "cpu"):
        if device != "cpu":
            raise ValueError("Topic runtime supports CPU only")
        self._path = Path(artifact_dir)
        manifest = inspect_artifact(self._path)
        self._taxonomy = load_taxonomy()
        self.model_id = manifest["model_id"]
        self.taxonomy_version = manifest["taxonomy_version"]
        self.taxonomy_sha256 = manifest["taxonomy_sha256"]
        self.weights_sha256 = manifest["weights_sha256"]
        self.artifact_manifest_sha256 = hashlib.sha256(
            (self._path / "artifact-manifest.json").read_bytes()).hexdigest()
        manifest_hash = self.artifact_manifest_sha256
        self.artifact_status = manifest["artifact_status"]
        self.production_ready = manifest["production_ready"]
        self.threshold = manifest["threshold"]
        self._lock = threading.Lock()

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.set_num_threads(2)
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self._path, local_files_only=True, trust_remote_code=False)
            self._model, info = AutoModelForSequenceClassification.from_pretrained(
                self._path, local_files_only=True, trust_remote_code=False,
                output_loading_info=True)
            if info.get("missing_keys") or info.get("mismatched_keys"):
                raise ArtifactError("MODEL_WEIGHTS_INCOMPLETE")
            if self._model.config.num_labels != len(self._taxonomy.labels):
                raise ArtifactError("MODEL_WEIGHTS_INCOMPLETE")
            self._model.to("cpu").eval()
            if (inspect_artifact(self._path) != manifest
                    or _sha256((self._path / "artifact-manifest.json").read_bytes()) != manifest_hash):
                raise ArtifactError("ARTIFACT_CHANGED")
        except ArtifactError:
            raise
        except Exception as exc:
            raise ArtifactError("MODEL_LOAD_FAILED") from exc

    def predict(self, items) -> list[dict]:
        import torch

        with self._lock:
            texts = [item.text for item in items]
            lengths = [len(self._tokenizer(text, truncation=False)["input_ids"])
                       for text in texts]
            truncated = [length > 128 for length in lengths]
            batch = self._tokenizer(texts, truncation=True, max_length=128,
                                    padding=True, return_tensors="pt")
            with torch.inference_mode():
                values = self._model(**batch).logits.float().cpu().tolist()
            decoded, _ = decode_logits(values, self.threshold, self._taxonomy)
            return [
                {"question_id": item.question_id, "labels": labels,
                 "scores": {label: _sigmoid(value) for label, value in
                            zip(self._taxonomy.labels, row)},
                 "truncated": was_truncated}
                for item, labels, row, was_truncated in
                zip(items, decoded, values, truncated)
            ]
