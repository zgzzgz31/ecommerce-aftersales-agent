from types import SimpleNamespace
from unittest.mock import Mock, patch

from knowledge_runtime.config import RuntimeSettings
from knowledge_runtime.vector_store import MilvusKnowledgeStore


def test_runtime_defaults_to_standalone_milvus(monkeypatch):
    monkeypatch.delenv("MILVUS_URI", raising=False)
    config = RuntimeSettings(_env_file=None)
    assert config.milvus_uri == "http://127.0.0.1:19530"
    assert not hasattr(config, "milvus_lite_path")
    assert config.reranker_model_name == "BAAI/bge-reranker-v2-m3"
    assert config.reranker_device == "cpu"
    assert config.reranker_batch_size == 4


def test_build_service_passes_standalone_uri_to_store():
    from knowledge_runtime.main import build_service
    embedder = SimpleNamespace(dimension=1024)
    store = Mock()
    reranker = Mock()
    settings = RuntimeSettings(_env_file=None)
    with (
        patch("knowledge_runtime.main.BgeM3Embedder", return_value=embedder),
        patch("knowledge_runtime.main.MilvusKnowledgeStore", return_value=store) as store_class,
        patch("knowledge_runtime.main.BgeReranker", return_value=reranker) as reranker_class,
    ):
        service = build_service(settings)
    store_class.assert_called_once_with("http://127.0.0.1:19530", "knowledge", 1024)
    reranker_class.assert_called_once_with("BAAI/bge-reranker-v2-m3", "cpu", 4)
    assert service.embedder is embedder
    assert service.store is store
    assert service.reranker is reranker


def test_store_accepts_standalone_http_uri_without_lite_path_handling():
    client = Mock()
    client.has_collection.return_value = True
    with patch("knowledge_runtime.vector_store.MilvusClient", return_value=client):
        store = MilvusKnowledgeStore("http://127.0.0.1:19530", "knowledge", 1024)
    assert store.client is client
    client.load_collection.assert_called_once_with("knowledge")


def test_context_budget_defaults_preserve_existing_runtime_settings():
    from app.config import Settings
    config = Settings(
        openai_api_base="https://example.invalid/v1",
        openai_api_key="test-key",
        model_name="test-model",
        database_url="sqlite+aiosqlite:///:memory:",
        _env_file=None,
    )
    assert config.max_tokens == 2048
    assert config.model_context_window == 18000
    assert config.max_output_tokens == 2000
    assert config.max_user_input_tokens == 4000
    assert config.tool_result_max_tokens == 3000
    assert config.context_safety_margin == 300
    assert config.summary_layer1_ratio == 0.7
    assert config.summary_trigger_ratio == 0.8
    assert config.tokenizer_ascii_chars_per_token == 4.0
    assert config.tokenizer_cjk_chars_per_token == 1.0
