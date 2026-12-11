"""应用配置管理"""
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """应用配置"""

    # LLM 配置
    openai_api_base: str
    openai_api_key: str
    model_name: str

    # 对话配置
    max_tokens: int = 2048
    temperature: float = 0.7
    answer_temperature: float = 0.0
    history_token_limit: int = 4000

    # Context budgeting
    model_context_window: int = 18000
    max_output_tokens: int = 2000
    max_user_input_tokens: int = 4000
    tool_result_max_tokens: int = 3000
    context_safety_margin: int = 300
    summary_layer1_ratio: float = 0.7
    summary_trigger_ratio: float = 0.8
    tokenizer_ascii_chars_per_token: float = 4.0
    tokenizer_cjk_chars_per_token: float = 1.0
    tokenizer_json_chars_per_token: float = 3.0

    @field_validator("debug", mode="before")
    @classmethod
    def _coerce_legacy_debug(cls, value):
        if isinstance(value, str) and value.lower() in {"release", "production", "prod"}:
            return False
        return value

    # 结构化提取配置
    extraction_temperature: float = 0.0
    extraction_model: str = "gpt-4o-mini"

    # FastAPI 配置
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    debug: bool = False
    admin_token: str | None = None

    # Persisted evaluation scheduling
    evaluation_timezone: str = "Asia/Shanghai"
    evaluation_schedule_hour: int = 0
    evaluation_schedule_minute: int = 0
    evaluation_dataset_path: str = "evals/ch04/retrieval-v1.jsonl"
    evaluation_output_dir: str = "reports/ch04"

    topic_classification_enabled: bool = False
    topic_runtime_url: str = "http://127.0.0.1:8020"
    topic_runtime_timeout_seconds: float = Field(default=30, gt=0)
    topic_classification_min_batch: int = Field(default=16, ge=1, le=32)
    topic_classification_batch_size: int = Field(default=32, ge=1, le=32)
    topic_model_id: str = ""

    # 日志配置
    log_level: str = "INFO"
    context_log_path: str = "log/app.log"

    # Langfuse request tracing
    langfuse_enabled: bool = True
    langfuse_public_key: str | None = Field(default=None, validation_alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str | None = Field(default=None, validation_alias="LANGFUSE_SECRET_KEY")
    langfuse_host: str | None = Field(default="http://localhost:3000", validation_alias="LANGFUSE_HOST")
    langfuse_metrics_timeout_seconds: float = Field(default=8.0, ge=0.1, le=30.0, validation_alias="LANGFUSE_METRICS_TIMEOUT_SECONDS")

    # 数据库配置
    database_url: str

    # 第三章知识库配置
    knowledge_runtime_url: str = "http://127.0.0.1:8010"
    knowledge_runtime_timeout_seconds: float = 30.0
    knowledge_source_dir: str = "knowledge-sources"
    knowledge_chunk_soft_limit: int = 800
    knowledge_overlap_target: int = 120
    knowledge_vectorize_batch_size: int = 16
    knowledge_retrieval_top_k: int = 5
    knowledge_retrieval_min_score: float = 0.44
    knowledge_dense_top_k: int = 50
    knowledge_bm25_top_k: int = 50
    knowledge_rerank_top_k: int = 10
    knowledge_rerank_min_score: float = 0.04430599988743972
    # Calibrated against evals/ch04/retrieval-v1.jsonl and the complete
    # four-strategy evaluation report recorded in evals/ch09/.
    knowledge_confidence_top1_min_score: float = 0.00010075232894224912
    knowledge_confidence_min_evidence_count: int = 2
    knowledge_confidence_min_score_margin: float = 0.0010670103628172
    knowledge_dialogue_idle_minutes: int = 10
    knowledge_extraction_batch_size: int = 20
    knowledge_dedupe_threshold: float = 0.90

    # 第五章 Workflow 配置
    workflow_checkpoint_path: str = ".data/workflow-checkpoints.db"
    workflow_max_agent_steps: int = 4
    workflow_max_agent_tokens: int = 6000
    workflow_intent_model_temperature: float = 0.0

    # MCP tool discovery
    mcp_logistics_url: str | None = None
    mcp_after_sales_url: str | None = None
    mcp_refresh_timeout_seconds: float = 10.0

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        # The shared .env also contains infrastructure-only variables used by
        # the Langfuse Compose stack. They must not prevent the API from
        # starting when the API does not consume them directly.
        extra = "ignore"


# 全局配置实例
settings = Settings()
