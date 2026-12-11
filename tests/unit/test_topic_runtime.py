"""HTTP and artifact gates for the isolated topic inference service."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.topics.taxonomy import load_taxonomy


TAXONOMY = load_taxonomy()


class FakePredictor:
    model_id = "ch10-topic-test"
    taxonomy_version = TAXONOMY.version
    taxonomy_sha256 = TAXONOMY.sha256
    weights_sha256 = "a" * 64
    artifact_status = "human_reviewed_candidate"
    production_ready = False

    def predict(self, items):
        return [
            {"question_id": item.question_id, "labels": list(TAXONOMY.labels[:2]),
             "scores": {label: 0.8 if label in TAXONOMY.labels[:2] else 0.1
                        for label in TAXONOMY.labels}, "truncated": False}
            for item in items
        ]


def test_factory_import_is_lightweight_and_lifespan_loads_once():
    from topic_runtime.main import create_app

    probe = subprocess.run([sys.executable, "-c", "from topic_runtime.main import create_app; "
                            "import sys; assert 'torch' not in sys.modules; "
                            "assert 'transformers' not in sys.modules"],
                           capture_output=True, text=True)
    assert probe.returncode == 0, probe.stderr
    calls = []
    def factory(path):
        calls.append(path)
        return FakePredictor()

    with TestClient(create_app(factory)) as client:
        assert client.get("/health").json() == {
            "ready": True, "model_id": "ch10-topic-test",
            "taxonomy_version": TAXONOMY.version, "taxonomy_sha256": TAXONOMY.sha256,
            "weights_sha256": "a" * 64, "artifact_status": "human_reviewed_candidate",
            "production_ready": False,
        }
        response = client.post("/v1/topics/classify", json={"items": [
            {"question_id": 50, "text": "买大了想退"},
            {"question_id": 51, "text": "其他问题"},
        ]})
        assert response.status_code == 200
        body = response.json()
        assert body["model_id"] == "ch10-topic-test"
        assert body["taxonomy_version"] == TAXONOMY.version
        assert [item["question_id"] for item in body["items"]] == [50, 51]
        assert all(len(item["labels"]) == 2 and len(item["scores"]) == 17
                   for item in body["items"])
        client.get("/health")
    assert len(calls) == 1


@pytest.mark.parametrize("items", [
    [],
    [{"question_id": n, "text": "有效"} for n in range(1, 34)],
    [{"question_id": 1, "text": "一"}, {"question_id": 1, "text": "二"}],
    [{"question_id": 1, "text": "  "}],
    [{"question_id": 1, "text": "字" * 2049}],
    [{"question_id": 0, "text": "有效"}],
])
def test_invalid_request_returns_422(items):
    from topic_runtime.main import create_app

    with TestClient(create_app(lambda path: FakePredictor())) as client:
        assert client.post("/v1/topics/classify", json={"items": items}).status_code == 422


def test_missing_artifact_stays_up_but_not_ready(tmp_path, monkeypatch):
    from topic_runtime.main import create_app

    monkeypatch.setenv("TOPIC_MODEL_DIR", str(tmp_path / "missing"))
    with TestClient(create_app()) as client:
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json()["ready"] is False
        assert health.json()["error_code"] == "MODEL_FILES_MISSING"
        response = client.post("/v1/topics/classify", json={"items": [
            {"question_id": 50, "text": "买大了想退"}]})
        assert response.status_code == 503
        assert response.json()["error_code"] == "MODEL_FILES_MISSING"
        assert str(tmp_path) not in response.text


def _artifact(tmp_path):
    path = tmp_path / "artifact"
    path.mkdir()
    authority = Path(__file__).resolve().parents[2] / "configs/ch10/topic-taxonomy.json"
    (path / "taxonomy.json").write_bytes(authority.read_bytes())
    weights = b"fixture weights"
    (path / "model.safetensors").write_bytes(weights)
    (path / "tokenizer.json").write_bytes(b"{}")
    (path / "tokenizer_config.json").write_bytes(b"{}")
    (path / "config.json").write_text(json.dumps({
        "problem_type": "multi_label_classification",
        "id2label": {str(i): label for i, label in enumerate(TAXONOMY.labels)},
        "label2id": {label: i for i, label in enumerate(TAXONOMY.labels)},
    }), encoding="utf-8")
    weight_hash = hashlib.sha256(weights).hexdigest()
    manifest = {"trained": True, "model_id": f"ch10-topic-{weight_hash[:16]}",
                "weights_sha256": weight_hash, "taxonomy_sha256": TAXONOMY.sha256,
                "taxonomy_version": TAXONOMY.version, "threshold": 0.3,
                "threshold_source": "validation", "dataset_manifest_sha256": "b" * 64,
                "artifact_status": "human_reviewed_candidate", "production_ready": False}
    (path / "thresholds.json").write_text(json.dumps({
        "split": "val", "threshold": 0.3, "selected": {"threshold": 0.3},
        "weights_sha256": weight_hash, "taxonomy_sha256": TAXONOMY.sha256,
        "dataset_manifest_sha256": "b" * 64,
    }), encoding="utf-8")
    names = ("config.json", "tokenizer.json", "tokenizer_config.json",
             "model.safetensors", "taxonomy.json", "thresholds.json")
    manifest["inference_file_sha256"] = {
        name: hashlib.sha256((path / name).read_bytes()).hexdigest() for name in names}
    (path / "artifact-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return path, manifest


@pytest.mark.parametrize("mutation", ["trained", "label_order", "hash", "weights_hash"])
def test_artifact_gate_rejects_invalid_evidence(tmp_path, mutation):
    from topic_runtime.predictor import inspect_artifact

    path, manifest = _artifact(tmp_path)
    if mutation == "trained":
        manifest["trained"] = False
    elif mutation == "label_order":
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        config["id2label"]["0"] = TAXONOMY.labels[1]
        (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        manifest["inference_file_sha256"]["config.json"] = hashlib.sha256(
            (path / "config.json").read_bytes()).hexdigest()
    elif mutation == "hash":
        (path / "tokenizer.json").write_bytes(b"corrupt")
    else:
        manifest["weights_sha256"] = "c" * 64
    (path / "artifact-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        inspect_artifact(path)


def test_artifact_gate_accepts_complete_bound_manifest(tmp_path):
    from topic_runtime.predictor import inspect_artifact

    path, manifest = _artifact(tmp_path)
    assert inspect_artifact(path)["model_id"] == manifest["model_id"]


def test_candidate_cannot_claim_production_ready(tmp_path):
    from topic_runtime.predictor import inspect_artifact

    path, manifest = _artifact(tmp_path)
    manifest["production_ready"] = True
    (path / "artifact-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        inspect_artifact(path)


def test_approved_artifact_without_receipt_is_not_ready(tmp_path):
    from topic_runtime.predictor import inspect_artifact

    path, manifest = _artifact(tmp_path)
    manifest.update({"artifact_status": "approved_for_activation", "production_ready": True})
    (path / "artifact-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        inspect_artifact(path)


def _promotion_evidence(tmp_path, path, manifest):
    candidate_hash = hashlib.sha256((path / "artifact-manifest.json").read_bytes()).hexdigest()
    wrapper = {"artifact_manifest_sha256": candidate_hash,
               "model_id": manifest["model_id"], "weights_sha256": manifest["weights_sha256"],
               "review_confirmation_sha256": manifest["review_confirmation_sha256"]}
    for gate, status in (("runtime_verification", "passed"),
                         ("deployment_verification", "passed"), ("code_review", "approved")):
        outcome = {"schema_version": 1, "model_id": manifest["model_id"],
                   "weights_sha256": manifest["weights_sha256"],
                   "artifact_manifest_sha256": candidate_hash,
                   "threshold": manifest["threshold"],
                   "test_report_sha256": manifest["test_report_sha256"],
                   "status": status}
        if gate == "runtime_verification":
            outcome.update({"sample_count": 1, "finite_logits": True,
                            "label_order": list(TAXONOMY.labels)})
        elif gate == "deployment_verification":
            outcome.update({"health_check_passed": True, "worker_gate_passed": True})
        else:
            outcome.update({"findings_closed": True, "reviewed_commit": "test-commit"})
        receipt = tmp_path / f"{gate}.json"
        receipt.write_text(json.dumps(outcome), encoding="utf-8")
        wrapper[gate] = {"status": status, "path": str(receipt),
                         "sha256": hashlib.sha256(receipt.read_bytes()).hexdigest()}
    readiness = tmp_path / "readiness.json"
    readiness.write_text(json.dumps(wrapper), encoding="utf-8")
    return readiness


def test_promoted_artifact_requires_bound_receipt(tmp_path):
    from topic_runtime.predictor import inspect_artifact
    from topic_training.artifacts import promote_artifact

    path, manifest = _artifact(tmp_path)
    manifest.update({"test_error_review_status": "complete", "unseen_review_status": "complete",
                     "review_confirmation_sha256": "c" * 64,
                     "test_report_sha256": "d" * 64})
    (path / "artifact-manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    readiness = _promotion_evidence(tmp_path, path, manifest)
    promote_artifact(path, readiness)
    approved = inspect_artifact(path)
    assert approved["production_ready"] is True
    assert (path / "readiness-evidence.json").read_bytes() == readiness.read_bytes()
    (path / "readiness-evidence.json").write_bytes(b"tampered")
    with pytest.raises(ValueError):
        inspect_artifact(path)


@pytest.mark.parametrize("changed_file", ["tokenizer.json", "artifact-manifest.json"])
def test_loader_rejects_artifact_changed_during_load(tmp_path, monkeypatch, changed_file):
    from topic_runtime.predictor import TopicPredictor

    path, _ = _artifact(tmp_path)

    class FakeTokenizer:
        @classmethod
        def from_pretrained(cls, model_dir, **kwargs):
            with (path / changed_file).open("ab") as stream:
                stream.write(b" ")
            return cls()

    class FakeModel:
        config = SimpleNamespace(num_labels=17)

        @classmethod
        def from_pretrained(cls, model_dir, **kwargs):
            return cls(), {"missing_keys": [], "mismatched_keys": []}

        def to(self, device):
            return self

        def eval(self):
            return self

    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(set_num_threads=lambda count: None))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=FakeTokenizer, AutoModelForSequenceClassification=FakeModel))
    with pytest.raises(ValueError):
        TopicPredictor(path)


def test_corrupt_artifact_returns_not_ready_without_importing_torch(tmp_path, monkeypatch):
    from topic_runtime.main import create_app

    path, _ = _artifact(tmp_path)
    (path / "tokenizer.json").write_bytes(b"corrupt")
    monkeypatch.setenv("TOPIC_MODEL_DIR", str(path))
    with TestClient(create_app()) as client:
        response = client.get("/health")
    assert response.status_code == 503
    assert response.json()["error_code"] == "ARTIFACT_INVALID"
    probe = subprocess.run([sys.executable, "-c", "from fastapi.testclient import TestClient\n"
                            "from topic_runtime.main import create_app\n"
                            "import sys\n"
                            "with TestClient(create_app()) as client:\n"
                            "    response = client.get('/health')\n"
                            "assert response.status_code == 503\n"
                            "assert response.json()['error_code'] == 'ARTIFACT_INVALID'\n"
                            "assert 'torch' not in sys.modules\n"],
                           env=os.environ.copy(), capture_output=True, text=True)
    assert probe.returncode == 0, probe.stderr


def test_malformed_predictor_output_returns_503():
    from topic_runtime.main import create_app

    class BadPredictor(FakePredictor):
        def predict(self, items):
            result = super().predict(items)
            result[0]["question_id"] = 999
            return result

    with TestClient(create_app(lambda path: BadPredictor())) as client:
        response = client.post("/v1/topics/classify", json={"items": [
            {"question_id": 50, "text": "有效"}]})
    assert response.status_code == 503
    assert response.json()["error_code"] == "MODEL_OUTPUT_INVALID"


def test_predictor_failure_returns_503():
    from topic_runtime.main import create_app

    class FailingPredictor(FakePredictor):
        def predict(self, items):
            raise RuntimeError("private model internals")

    with TestClient(create_app(lambda path: FailingPredictor())) as client:
        response = client.post("/v1/topics/classify", json={"items": [
            {"question_id": 50, "text": "有效"}]})
    assert response.status_code == 503
    assert response.json()["error_code"] == "INFERENCE_FAILED"
    assert "private" not in response.text


def test_concurrent_requests_do_not_overlap_predictor_work():
    from topic_runtime.main import create_app

    class SlowPredictor(FakePredictor):
        active = 0
        maximum = 0
        lock = threading.Lock()

        def predict(self, items):
            with self.lock:
                self.active += 1
                self.maximum = max(self.maximum, self.active)
            time.sleep(0.05)
            with self.lock:
                self.active -= 1
            return super().predict(items)

    predictor = SlowPredictor()
    with TestClient(create_app(lambda path: predictor)) as client:
        with __import__("concurrent.futures", fromlist=["ThreadPoolExecutor"]).ThreadPoolExecutor(
                max_workers=3) as executor:
            requests = [executor.submit(client.post, "/v1/topics/classify", json={"items": [
                {"question_id": index, "text": "有效"}]}) for index in range(1, 4)]
            assert all(request.result().status_code == 200 for request in requests)
    assert predictor.maximum == 1
