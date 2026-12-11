"""Behavior contracts shared by training, runtime, and the application."""

import hashlib
import importlib
import json
from pathlib import Path

import pytest
from pydantic import ValidationError


def taxonomy_module():
    return importlib.import_module("app.topics.taxonomy")


def test_two_topics_and_other_are_not_mutually_exclusive():
    api = taxonomy_module()
    taxonomy = api.load_taxonomy()
    assert api.validate_labels(["其他", "发票"], taxonomy) == ["发票", "其他"]
    assert api.encode_labels(["尺码", "退换货"], taxonomy) == [1., 0., 1.] + [0.] * 14


def test_default_taxonomy_is_independent_of_working_directory(tmp_path, monkeypatch):
    api = taxonomy_module()
    monkeypatch.chdir(tmp_path)
    taxonomy = api.load_taxonomy()
    assert api.encode_labels(["评价", "其他"], taxonomy) == [0.] * 15 + [1., 1.]


def test_explicit_taxonomy_preserves_order_and_hashes_actual_bytes(tmp_path):
    api = taxonomy_module()
    source = Path(__file__).resolve().parents[2] / "configs/ch10/topic-taxonomy.json"
    raw = source.read_bytes()
    path = tmp_path / "taxonomy.json"
    path.write_bytes(raw)
    before = api.load_taxonomy(str(path))
    assert before.sha256 == hashlib.sha256(raw).hexdigest()
    data = json.loads(raw)
    data["labels"][0], data["labels"][2] = data["labels"][2], data["labels"][0]
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    after = api.load_taxonomy(str(path))
    assert after.sha256 != before.sha256
    assert api.encode_labels(["尺码"], after) == [1.] + [0.] * 16


@pytest.mark.parametrize("change", ["duplicate", "short", "blank", "version", "missing_other"])
def test_loader_rejects_malformed_taxonomies(tmp_path, change):
    source = Path(__file__).resolve().parents[2] / "configs/ch10/topic-taxonomy.json"
    data = json.loads(source.read_bytes())
    if change == "duplicate":
        data["labels"][1] = data["labels"][0]
    elif change == "short":
        data["labels"].pop()
    elif change == "blank":
        data["labels"][0]["name"] = " "
    elif change == "version":
        data["version"] = " "
    else:
        data["labels"][-1]["name"] = "未覆盖"
    path = tmp_path / "invalid.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        taxonomy_module().load_taxonomy(str(path))


@pytest.mark.parametrize("labels", [[], ["物流", "物流"], ["不存在"], [1], "物流", None])
def test_invalid_labels_are_rejected(labels):
    api = taxonomy_module()
    with pytest.raises(ValueError):
        api.encode_labels(labels, api.load_taxonomy())


def test_decoding_uses_independent_stable_sigmoids_and_counts_only_fallbacks():
    api = taxonomy_module()
    logits = [[1000., -1000., 1000.] + [-1000.] * 14,
              [-1000.] * 17, [-1000.] * 16 + [1000.]]
    assert api.decode_logits(logits, .5, api.load_taxonomy()) == (
        [["退换货", "尺码"], ["其他"], ["其他"]], 1)
    assert api.decode_logits([[0.] * 17], .5, api.load_taxonomy()) == (
        [list(api.load_taxonomy().labels)], 0)
    assert api.decode_logits([], .5, api.load_taxonomy()) == ([], 0)


@pytest.mark.parametrize("logits,threshold", [
    ([[0.] * 16], .5), ([[float("nan")] * 17], .5),
    ([[float("inf")] * 17], .5), ([["0"] * 17], .5),
    ([[True] * 17], .5), ([[0.] * 17], float("nan")),
    ([[0.] * 17], -0.1), ([[0.] * 17], 1.1),
])
def test_decoding_rejects_invalid_values(logits, threshold):
    api = taxonomy_module()
    with pytest.raises(ValueError):
        api.decode_logits(logits, threshold, api.load_taxonomy())


def test_input_schema_preserves_text_and_rejects_duplicate_question_ids():
    schemas = importlib.import_module("app.topics.schemas")
    request = schemas.TopicClassificationRequest(items=[{"question_id": 1, "text": " 买大了想退 "}])
    assert request.items[0].text == " 买大了想退 "
    with pytest.raises(ValidationError):
        schemas.TopicClassificationRequest(items=[{"question_id": 1, "text": "退货"}] * 2)


@pytest.mark.parametrize("items", [[], [{"question_id": 1, "text": " "}],
    [{"question_id": 0, "text": "退货"}], [{"question_id": True, "text": "退货"}],
    [{"question_id": 1, "text": "字" * 2049}],
    [{"question_id": i + 1, "text": "退货"} for i in range(33)]])
def test_request_schema_enforces_classifier_input_limits(items):
    schemas = importlib.import_module("app.topics.schemas")
    with pytest.raises(ValidationError):
        schemas.TopicClassificationRequest(items=items)


def test_output_schema_validates_all_scores_and_normalizes_label_order():
    schemas = importlib.import_module("app.topics.schemas")
    scores = dict.fromkeys(taxonomy_module().load_taxonomy().labels, .5)
    result = schemas.TopicPrediction(question_id=1, labels=["其他", "发票"], scores=scores)
    assert result.labels == ["发票", "其他"]
    assert result.truncated is False
    for bad in ({**scores, "物流": float("nan")}, {**scores, "物流": 1.01},
                {**scores, "物流": -0.01}, {**scores, "物流": float("inf")},
                {"物流": .5}, {**scores, "未知": .5}):
        with pytest.raises(ValidationError):
            schemas.TopicPrediction(question_id=1, labels=["物流"], scores=bad)
    with pytest.raises(ValidationError):
        schemas.TopicPrediction(question_id=1, labels=["未知"], scores=scores)


def test_metadata_rejects_taxonomy_order_version_and_hash_mismatches():
    schemas = importlib.import_module("app.topics.schemas")
    taxonomy = taxonomy_module().load_taxonomy()
    metadata = dict(model_id="candidate-1", taxonomy_version=taxonomy.version,
                    taxonomy_sha256=taxonomy.sha256, labels=list(taxonomy.labels), threshold=.5)
    assert schemas.TopicModelMetadata(**metadata).threshold == .5
    for changes in ({"labels": list(reversed(taxonomy.labels))}, {"taxonomy_version": "wrong"},
                    {"taxonomy_sha256": "0" * 64}, {"threshold": float("nan")},
                    {"threshold": 1.1}, {"model_id": " "}):
        with pytest.raises(ValidationError):
            schemas.TopicModelMetadata(**{**metadata, **changes})


def test_response_rejects_duplicate_ids_and_blank_model_identity():
    schemas = importlib.import_module("app.topics.schemas")
    taxonomy = taxonomy_module().load_taxonomy()
    item = dict(question_id=1, labels=["物流"], scores=dict.fromkeys(taxonomy.labels, .5))
    valid = dict(model_id="candidate-1", taxonomy_version=taxonomy.version, items=[item])
    assert schemas.TopicClassificationResponse(**valid).items[0].question_id == 1
    for changes in ({"items": [item, item]}, {"model_id": " "}, {"taxonomy_version": " "},
                    {"taxonomy_version": "wrong-version"}):
        with pytest.raises(ValidationError):
            schemas.TopicClassificationResponse(**{**valid, **changes})
