import json
import math
from pathlib import Path

import pytest

from app.topics.taxonomy import load_taxonomy
from topic_training.metrics import select_threshold
from topic_training.artifacts import export_artifact, promote_artifact, validate_artifact_files
from topic_training.evaluate import (_confirmed_rows, _hash, _real_pool_review,
                                     finalize_human_reviews)


def _json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                    encoding="utf-8")


def _synthetic_root(tmp_path, monkeypatch):
    from topic_training import evaluate

    monkeypatch.setattr(evaluate, "__file__", str(tmp_path / "topic_training" / "evaluate.py"))
    return tmp_path


def _fixture_hashes(monkeypatch, replacements):
    from topic_training import evaluate

    actual_hash = evaluate._hash
    monkeypatch.setattr(evaluate, "_hash", lambda raw: replacements.get(raw, actual_hash(raw)))


def _valid_export(tmp_path):
    taxonomy = load_taxonomy()
    best = tmp_path / "best"
    best.mkdir()
    _json(best / "config.json", {
        "problem_type": "multi_label_classification",
        "id2label": {str(i): label for i, label in enumerate(taxonomy.labels)},
        "label2id": {label: i for i, label in enumerate(taxonomy.labels)}})
    (best / "model.safetensors").write_bytes(b"weights")
    (best / "tokenizer.json").write_text("{}")
    (best / "tokenizer_config.json").write_text("{}")
    weights = _hash(b"weights")
    _json(best / "training_completion.json", {
        "trained": True, "training_completed": True,
        "taxonomy_sha256": taxonomy.sha256, "taxonomy_version": taxonomy.version,
        "label_order": list(taxonomy.labels), "val_sha256": "v", "base_model": "base",
        "model_revision": "revision", "dataset_manifest_sha256": "dataset",
        "review_decisions_sha256": "decisions", "versions": {},
        "trainable_parameter_count": 17})
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    validation = {"split": "val", "sample_count": 161, "val_sha256": "v",
                  "weights_sha256": weights, "taxonomy_sha256": taxonomy.sha256,
                  "dataset_manifest_sha256": "dataset", "threshold": .3,
                  "selected": {"threshold": .3}}
    _json(evaluation / "validation-thresholds.json", validation)
    report = {"split": "test", "sample_count": 161, "weights_sha256": weights,
              "threshold": .3, "validation_thresholds_sha256": _hash(
                  (evaluation / "validation-thresholds.json").read_bytes()),
              "dataset_manifest_sha256": "dataset", "taxonomy_sha256": taxonomy.sha256}
    _json(evaluation / "test-report.json", report)
    (evaluation / "test-errors.jsonl").write_bytes(b"")
    _json(evaluation / "test-error-review.json", {
        "status": "pending", "reviewed_count": 0, "error_count": 0,
        "test_report_sha256": _hash((evaluation / "test-report.json").read_bytes()),
        "test_errors_sha256": _hash(b""), "weights_sha256": weights, "threshold": .3})
    return best, evaluation


def test_threshold_uses_macro_f1_and_nearest_half_tie():
    taxonomy = load_taxonomy()
    labels = [[1 if i == 0 else 0 for i in range(17)]]
    logits = [[0.0] + [-10.0] * 16]
    result = select_threshold(logits, labels, taxonomy)
    assert result["threshold"] == 0.5
    assert [row["threshold"] for row in result["candidates"]] == [i / 100 for i in range(25, 76, 5)]
    assert result["baseline_0_5"]["macro_f1"] == result["selected"]["macro_f1"]


def test_threshold_rejects_nonfinite_logits():
    taxonomy = load_taxonomy()
    with pytest.raises(ValueError):
        select_threshold([[float("nan")] + [0.0] * 16], [[0] * 16 + [1]], taxonomy)


def test_threshold_optimizes_validation_macro_f1():
    taxonomy = load_taxonomy()
    truth = [[1] + [0] * 16]
    logits = [[math.log(.47 / .53), math.log(.43 / .57)] + [-10.0] * 15]
    result = select_threshold(logits, truth, taxonomy)
    assert result["threshold"] == 0.45
    assert result["selected"]["macro_f1"] > result["baseline_0_5"]["macro_f1"]


def test_export_rejects_pending_training(tmp_path):
    taxonomy = load_taxonomy()
    best = tmp_path / "best"
    best.mkdir()
    (best / "config.json").write_text("{}")
    (best / "model.safetensors").write_bytes(b"weights")
    (best / "tokenizer.json").write_text("{}")
    completion = {"trained": False, "training_completed": False,
                  "taxonomy_sha256": taxonomy.sha256, "label_order": list(taxonomy.labels)}
    (best / "training_completion.json").write_text(json.dumps(completion))
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    (evaluation / "validation-thresholds.json").write_text("{}")
    (evaluation / "test-report.json").write_text("{}")
    (evaluation / "test-error-review.json").write_text("{}")
    with pytest.raises(ValueError, match="completed"):
        export_artifact(best, evaluation / "validation-thresholds.json",
                        evaluation / "test-error-review.json", tmp_path / "out")


def test_valid_export_then_tampered_test_report_fails(tmp_path):
    best, evaluation = _valid_export(tmp_path)
    out = export_artifact(best, evaluation / "validation-thresholds.json",
                          evaluation / "test-error-review.json", tmp_path / "out")
    manifest = json.loads((out / "artifact-manifest.json").read_bytes())
    assert set(manifest["inference_file_sha256"]) == {
        "config.json", "tokenizer.json", "tokenizer_config.json",
        "model.safetensors", "taxonomy.json", "thresholds.json"}
    validate_artifact_files(out, manifest)
    report = json.loads((evaluation / "test-report.json").read_bytes())
    report["threshold"] = .5
    _json(evaluation / "test-report.json", report)
    with pytest.raises(ValueError, match="Frozen test report mismatch"):
        export_artifact(best, evaluation / "validation-thresholds.json",
                        evaluation / "test-error-review.json", tmp_path / "tampered")


@pytest.mark.parametrize("name", ["config.json", "tokenizer.json", "thresholds.json"])
def test_promotion_rejects_tampered_inference_file(tmp_path, name):
    best, evaluation = _valid_export(tmp_path)
    out = export_artifact(best, evaluation / "validation-thresholds.json",
                          evaluation / "test-error-review.json", tmp_path / "out")
    (out / name).write_bytes(b'{"tampered":true}')
    _json(tmp_path / "readiness.json", {})
    with pytest.raises(ValueError, match="Inference file hash mismatch"):
        promote_artifact(out, tmp_path / "readiness.json")


def test_exact_review_parser_rejects_malformed_row():
    raw = ("## Six unseen challenge labels\n"
           + "\n".join(f"- U{i:02} question {i} → 质量问题、保修维修" for i in range(1, 7))
           + "\n").encode("utf-8")
    rows = _confirmed_rows(raw, heading="## Six unseen challenge labels",
                           pattern=r"- (U\d{2}) (.+) → (.+)", expected_count=6)
    assert rows[1] == ("U02", "question 2", "质量问题、保修维修")
    changed = raw.decode("utf-8").replace("U02 question 2 →", "U02 question 2 → other ")
    with pytest.raises(ValueError, match="row format"):
        _confirmed_rows(changed.encode(), heading="## Six unseen challenge labels",
                        pattern=r"- (U\d{2}) question \d+ → (?:质量问题|保修维修|、)+",
                        expected_count=6)


def test_real_pool_requires_exact_confirmed_rows(tmp_path, monkeypatch):
    from topic_training import evaluate

    root = _synthetic_root(tmp_path, monkeypatch)
    source = root / ".data/ch10/low-confidence-pool-suggestions-v1.jsonl"
    confirmation = root / ".superpowers/sdd/2026-11-13-ch10-topic-classifier/real-pool-human-confirmation.md"
    source.parent.mkdir(parents=True)
    confirmation.parent.mkdir(parents=True)
    texts = [f"synthetic question {i}" for i in range(1, 8)]
    counts = [1, 1, 1, 3, 1, 1, 2]
    rows = [{"text": text, "raw_hash": _hash(text.encode()), "origin": "unknown",
             "original_labels": None, "suggested_labels": ["物流"]}
            for text, count in zip(texts, counts) for _ in range(count)]
    _jsonl(source, rows)
    confirmation.write_bytes((
        "Confirmed labels by shown phrase:\n\n> 已逐条核对，以上标签全部正确\n\n"
        + "\n".join(f"- R{i:02} {text}{f' ({count}records)' if count > 1 else ''} → 物流"
                    for i, (text, count) in enumerate(zip(texts, counts), 1)) + "\n").encode("utf-8"))
    original_confirmation = confirmation.read_bytes()
    _fixture_hashes(monkeypatch, {
        source.read_bytes(): "8f593c5d4b6c7b5696c976878ffb1860353aa1e677fa5e92fd6b3cae7cc4ec0f",
        confirmation.read_bytes(): "acc1b7282e0a9a0e3787c4db2a2b0257cf2437e75604695181add3d121e2ed20"})
    monkeypatch.setattr(evaluate, "_infer", lambda texts, *_: ([[0.0] * 17 for _ in texts],
                                                                 [False] * len(texts)))
    report = _real_pool_review(root, tmp_path, None, None, "cpu",
                               {"max_length": 128, "dataset_manifest_sha256": "dataset"},
                               load_taxonomy(), .3, "weights")
    assert report["record_weighted"]["sample_count"] == 10
    assert report["unique_questions"]["sample_count"] == 7
    assert [row["count"] for row in report["confirmed_rows"]] == [1, 1, 1, 3, 1, 1, 2]
    confirmation.write_text(confirmation.read_text(encoding="utf-8").replace(
        "R02 synthetic question 2", "R02 different question"), encoding="utf-8")
    with pytest.raises(ValueError, match="Human-confirmed real-pool evidence mismatch"):
        _real_pool_review(root, tmp_path, None, None, "cpu",
                          {"max_length": 128, "dataset_manifest_sha256": "dataset"},
                          load_taxonomy(), .3, "weights")
    confirmation.write_bytes(original_confirmation.replace(
        "R02 synthetic question 2 → 物流".encode(),
        "R02 synthetic question 2 → 退换货".encode()))
    _fixture_hashes(monkeypatch, {confirmation.read_bytes():
        "acc1b7282e0a9a0e3787c4db2a2b0257cf2437e75604695181add3d121e2ed20"})
    with pytest.raises(ValueError, match="suggested/confirmed labels differ"):
        _real_pool_review(root, tmp_path, None, None, "cpu",
                          {"max_length": 128, "dataset_manifest_sha256": "dataset"},
                          load_taxonomy(), .3, "weights")


def test_promotion_rejects_status_only_receipts(tmp_path):
    best, evaluation = _valid_export(tmp_path)
    out = export_artifact(best, evaluation / "validation-thresholds.json",
                          evaluation / "test-error-review.json", tmp_path / "out")
    manifest_path = out / "artifact-manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    manifest.update({"artifact_status": "human_reviewed_candidate",
                     "test_error_review_status": "complete", "unseen_review_status": "complete",
                     "review_confirmation_sha256": "confirmation"})
    _json(manifest_path, manifest)
    wrapper = {"artifact_manifest_sha256": _hash(manifest_path.read_bytes()),
               "model_id": manifest["model_id"], "weights_sha256": manifest["weights_sha256"],
               "review_confirmation_sha256": "confirmation"}
    for key, status in (("runtime_verification", "passed"),
                        ("deployment_verification", "passed"), ("code_review", "approved")):
        receipt = tmp_path / f"{key}.json"
        _json(receipt, {"status": status})
        wrapper[key] = {"status": status, "path": str(receipt),
                        "sha256": _hash(receipt.read_bytes())}
    _json(tmp_path / "readiness.json", wrapper)
    with pytest.raises(ValueError, match="outcome is not bound"):
        promote_artifact(out, tmp_path / "readiness.json")


def test_human_finalizer_binds_error_question_to_frozen_report(tmp_path, monkeypatch):
    from topic_training import evaluate

    root = _synthetic_root(tmp_path, monkeypatch)
    taxonomy = load_taxonomy()
    lines = (27, 32, 38, 60, 62, 78, 99)
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    errors = [{"line": line, "text": f"synthetic error {line}",
               "text_sha256": _hash(f"synthetic error {line}".encode()),
               "true_labels": ["物流"], "predicted_labels": ["退换货"],
               "probabilities": {label: 0.4 for label in taxonomy.labels},
               "review_status": "pending", "reviewed_labels": None} for line in lines]
    report = {"samples": [{key: value for key, value in error.items()
                           if key not in ("review_status", "reviewed_labels")} for error in errors],
              "threshold": 0.3, "weights_sha256": "weights",
              "dataset_manifest_sha256": "dataset", "split_sha256": "test",
              "label_order": list(taxonomy.labels)}
    _json(evaluation / "test-report.json", report)
    _jsonl(evaluation / "test-errors.jsonl", errors)
    error_bytes = (evaluation / "test-errors.jsonl").read_bytes()
    _json(evaluation / "test-error-review.json", {
        "status": "pending", "error_count": 7, "test_errors_sha256": _hash(error_bytes),
        "test_report_sha256": _hash((evaluation / "test-report.json").read_bytes()),
        "weights_sha256": report["weights_sha256"], "threshold": report["threshold"]})
    challenge_path = root / ".data/ch10/unseen-review.jsonl"
    challenge_path.parent.mkdir(parents=True)
    challenge = [{"id": f"U{i:02}", "text": f"synthetic challenge {i}",
                  "proposed_labels": ["物流"], "review_status": "pending"}
                 for i in range(1, 7)]
    _jsonl(challenge_path, challenge)
    _json(evaluation / "unseen-review-check.json", {
        "source_sha256": _hash(challenge_path.read_bytes()),
        "checks": [{"near_duplicate_at_0_92": False,
                    "exact_normalized_overlap": False} for _ in challenge],
        "scope": "synthetic fixture"})
    confirmation = root / "confirmation.md"
    confirmation.write_bytes((
        "## Six unseen challenge labels\n\n"
        + "\n".join(f"- U{i:02} synthetic challenge {i} → 物流" for i in range(1, 7))
        + "\n\n## Seven frozen test mismatches\n\n"
        + "\n".join(f"- E{line} original物流; model退换货." for line in lines) + "\n").encode("utf-8"))
    _fixture_hashes(monkeypatch, {confirmation.read_bytes():
        "8957b93608557c821505d81be6d8aa29236997e0caf0a2b1281e6163d58c5c6e"})
    monkeypatch.setattr(evaluate, "_completion", lambda *_: (
        {"max_length": 128, "dataset_manifest_sha256": report["dataset_manifest_sha256"]},
        report["weights_sha256"]))
    monkeypatch.setattr(evaluate, "_load_runtime", lambda *_: (None, None, "cpu"))
    monkeypatch.setattr(evaluate, "_infer", lambda texts, *_: (
        [[0.0] * 17 for _ in texts], [False] * len(texts)))
    finalize_human_reviews(Path("unused"), evaluation, confirmation)
    reviewed = [json.loads(line) for line in (evaluation / "test-errors-reviewed.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(reviewed) == 7
    assert reviewed[0]["text_sha256"] == report["samples"][0]["text_sha256"]
    assert reviewed[0]["test_report_sha256"] == _hash((evaluation / "test-report.json").read_bytes())
    changed = [json.loads(line) for line in error_bytes.decode("utf-8").splitlines()]
    changed[0]["text"] = "Different question"
    (evaluation / "test-errors.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in changed), encoding="utf-8")
    pending = json.loads((evaluation / "test-error-review.json").read_bytes())
    pending["status"] = "pending"
    pending["test_errors_sha256"] = _hash((evaluation / "test-errors.jsonl").read_bytes())
    _json(evaluation / "test-error-review.json", pending)
    with pytest.raises(ValueError, match="Error rows differ"):
        finalize_human_reviews(Path("unused"), evaluation, confirmation)
    (evaluation / "test-errors.jsonl").write_bytes(error_bytes)
    pending["test_errors_sha256"] = _hash(error_bytes)
    _json(evaluation / "test-error-review.json", pending)
    confirmation.write_bytes(confirmation.read_bytes().replace(
        "U02 synthetic challenge 2 → 物流".encode(),
        "U02 synthetic challenge 2 → 物流、其他".encode()))
    _fixture_hashes(monkeypatch, {confirmation.read_bytes():
        "8957b93608557c821505d81be6d8aa29236997e0caf0a2b1281e6163d58c5c6e"})
    with pytest.raises(ValueError, match="does not cover challenge U02"):
        finalize_human_reviews(Path("unused"), evaluation, confirmation)
