from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class RuntimeSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    bge_model_name: Literal["BAAI/bge-m3"] = "BAAI/bge-m3"
    bge_device: str = "cpu"
    bge_batch_size: int = 4
    bge_max_length: int = 1024
    milvus_uri: str = "http://127.0.0.1:19530"
    milvus_collection: str = "knowledge"
    reranker_model_name: Literal["BAAI/bge-reranker-v2-m3"] = (
        "BAAI/bge-reranker-v2-m3"
    )
    reranker_device: str = "cpu"
    reranker_batch_size: int = 4
    runtime_host: str = "127.0.0.1"
    runtime_port: int = 8010
