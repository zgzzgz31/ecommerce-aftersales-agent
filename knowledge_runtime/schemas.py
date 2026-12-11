from typing import Literal

from pydantic import BaseModel, Field, model_validator


class EmbeddingRequest(BaseModel):
    texts: list[str] = Field(min_length=1)


class EmbeddingResponse(BaseModel):
    vectors: list[list[float]]
    dimension: int = Field(gt=0)


class KnowledgeUpsertItem(BaseModel):
    id: int
    text: str
    category: str
    content_type: str | None
    is_key_clause: bool
    section_path: str | None


class KnowledgeUpsertRequest(BaseModel):
    items: list[KnowledgeUpsertItem] = Field(min_length=1)

    @model_validator(mode="after")
    def reject_duplicate_ids(self):
        ids = [item.id for item in self.items]
        if len(ids) != len(set(ids)):
            raise ValueError("items must not contain duplicate ids")
        return self


class KnowledgeUpsertResponse(BaseModel):
    ids: list[int]


class KnowledgeDeleteRequest(BaseModel):
    ids: list[int] = Field(min_length=1)

    @model_validator(mode="after")
    def reject_non_positive_ids(self):
        if any(item_id <= 0 for item_id in self.ids):
            raise ValueError("ids must contain only positive integers")
        return self


class KnowledgeDeleteResponse(BaseModel):
    delete_count: int = Field(ge=0)


class KnowledgeResetResponse(BaseModel):
    status: Literal["reset"] = "reset"


RetrievalStrategy = Literal["dense", "bm25", "hybrid", "hybrid_rerank"]


class KnowledgeFilter(BaseModel):
    category: str | None = None
    content_type: str | None = None
    is_key_clause: bool | None = None


class KnowledgeSearchRequest(BaseModel):
    dense_query: str = Field(min_length=1)
    bm25_query: str = Field(min_length=1)
    strategy: RetrievalStrategy = "hybrid_rerank"
    filters: KnowledgeFilter = Field(default_factory=KnowledgeFilter)
    dense_limit: int = Field(default=50, ge=1, le=100)
    bm25_limit: int = Field(default=50, ge=1, le=100)
    limit: int = Field(default=10, ge=1, le=50)

    @property
    def query(self) -> str:
        return self.dense_query

    @property
    def top_k(self) -> int:
        return self.limit


class SearchHit(BaseModel):
    id: int
    score: float


class KnowledgeSearchResponse(BaseModel):
    hits: list[SearchHit]
