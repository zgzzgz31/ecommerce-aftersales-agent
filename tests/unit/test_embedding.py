import numpy as np
import pytest
from unittest.mock import call, patch

from knowledge_runtime.embedding import BgeM3Embedder, normalize_rows
from knowledge_runtime.config import RuntimeSettings


def test_normalize_rows_produces_unit_vectors():
    result = normalize_rows(np.array([[3.0, 4.0]], dtype=np.float32))
    assert np.allclose(result, [[0.6, 0.8]])


def test_normalize_rows_rejects_zero_vector():
    with pytest.raises(ValueError, match="zero-length"):
        normalize_rows(np.zeros((1, 2), dtype=np.float32))


@pytest.mark.parametrize(("device", "use_fp16"), [("cpu", False), ("cuda:0", True)])
def test_bge_m3_embedder_uses_dense_only_normalized_embeddings(device, use_fp16):
    with patch("knowledge_runtime.embedding.BGEM3FlagModel") as model_class:
        model_class.return_value.encode.return_value = {
            "dense_vecs": np.array([[3.0, 4.0]], dtype=np.float32)
        }

        embedder = BgeM3Embedder("test/bge-m3", device, batch_size=8, max_length=512)
        result = embedder.encode(["shipping question"])

    assert np.allclose(result, [[0.6, 0.8]])
    assert embedder.dimension == 2
    model_class.assert_called_once_with("test/bge-m3", use_fp16=use_fp16, devices=device)
    assert model_class.return_value.encode.call_args_list == [
        call(
            ["dimension probe"],
            batch_size=8,
            max_length=512,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        ),
        call(
            ["shipping question"],
            batch_size=8,
            max_length=512,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        ),
    ]


@pytest.mark.parametrize("length", [7, 8])
def test_embedder_rejects_complete_over_budget_tokens_before_encoding(length):
    """Removing the actual-tokenizer length gate would silently truncate the input."""
    with patch("knowledge_runtime.embedding.BGEM3FlagModel") as model_class:
        model = model_class.return_value
        model.encode.return_value = {"dense_vecs": [[3.0, 4.0]]}
        model.tokenizer.return_value = {"input_ids": [[0, 1, 2]]}
        embedder = BgeM3Embedder("BAAI/bge-m3", "cpu", 4, 6)
        model.encode.reset_mock()

        def tokenize(texts, *, truncation, padding, add_special_tokens):
            assert texts == ["private"]
            assert truncation is False
            assert padding is False
            assert add_special_tokens is True
            return {"input_ids": [list(range(length))]}

        model.tokenizer.side_effect = tokenize
        with pytest.raises(ValueError, match="token budget") as error:
            embedder.encode(["private"])
        assert "private" not in str(error.value)
        assert model.encode.call_count == 0


def test_embedder_accepts_exact_token_budget_without_splitting():
    """Rejecting equality or splitting canonical input breaks one-row/one-vector identity."""
    with patch("knowledge_runtime.embedding.BGEM3FlagModel") as model_class:
        model = model_class.return_value
        model.encode.return_value = {"dense_vecs": [[3.0, 4.0]]}
        model.tokenizer.return_value = {"input_ids": [[0, 1, 2]]}
        embedder = BgeM3Embedder("BAAI/bge-m3", "cpu", 4, 6)
        model.tokenizer.return_value = {"input_ids": [[0, 1, 2, 3, 4, 5]]}
        assert np.allclose(embedder.encode(["complete canonical input"]), [[0.6, 0.8]])


@pytest.mark.parametrize("model_name", ["other/model", "baai/bge-m3", "BAAI/bge-m3 "])
def test_runtime_configuration_rejects_model_substitution(monkeypatch, model_name):
    """Allowing a different model identity would mix incompatible vector spaces."""
    monkeypatch.setenv("BGE_MODEL_NAME", model_name)
    with pytest.raises(ValueError, match="BAAI/bge-m3"):
        RuntimeSettings(_env_file=None)
