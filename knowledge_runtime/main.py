from collections.abc import Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from knowledge_runtime.config import RuntimeSettings
from knowledge_runtime.embedding import BgeM3Embedder
from knowledge_runtime.reranker import BgeReranker
from knowledge_runtime.schemas import (
    EmbeddingRequest,
    EmbeddingResponse,
    KnowledgeDeleteRequest,
    KnowledgeDeleteResponse,
    KnowledgeResetResponse,
    KnowledgeSearchRequest,
    KnowledgeSearchResponse,
    KnowledgeUpsertRequest,
    KnowledgeUpsertResponse,
)
from knowledge_runtime.service import KnowledgeRuntimeService
from knowledge_runtime.vector_store import MilvusKnowledgeStore


def build_service(settings: RuntimeSettings) -> KnowledgeRuntimeService:
    embedder = BgeM3Embedder(
        settings.bge_model_name,
        settings.bge_device,
        settings.bge_batch_size,
        settings.bge_max_length,
    )
    store = MilvusKnowledgeStore(
        settings.milvus_uri,
        settings.milvus_collection,
        embedder.dimension,
    )
    reranker = BgeReranker(
        settings.reranker_model_name,
        settings.reranker_device,
        settings.reranker_batch_size,
    )
    return KnowledgeRuntimeService(embedder, store, reranker)


def create_app(
    service_factory: Callable[[], KnowledgeRuntimeService] | None = None,
) -> FastAPI:
    runtime_settings = RuntimeSettings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        service = service_factory() if service_factory else build_service(runtime_settings)
        app.state.knowledge = service
        yield
        service.close()

    app = FastAPI(title="MewHelp Knowledge Runtime", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request) -> dict:
        service = request.app.state.knowledge
        return {
            "status": "ok",
            "model": service.embedder.name,
            "dimension": service.embedder.dimension,
            "collection": service.store.collection,
        }

    @app.post("/v1/embeddings", response_model=EmbeddingResponse)
    def embeddings(body: EmbeddingRequest, request: Request) -> EmbeddingResponse:
        vectors = request.app.state.knowledge.embed(body.texts)
        return EmbeddingResponse(vectors=vectors, dimension=len(vectors[0]))

    @app.post("/v1/knowledge/upsert", response_model=KnowledgeUpsertResponse)
    def upsert(
        body: KnowledgeUpsertRequest, request: Request
    ) -> KnowledgeUpsertResponse:
        ids = request.app.state.knowledge.upsert(body.items)
        return KnowledgeUpsertResponse(ids=ids)

    @app.post("/v1/knowledge/delete", response_model=KnowledgeDeleteResponse)
    def delete(
        body: KnowledgeDeleteRequest, request: Request
    ) -> KnowledgeDeleteResponse:
        delete_count = request.app.state.knowledge.delete(body.ids)
        return KnowledgeDeleteResponse(delete_count=delete_count)

    @app.post("/v1/knowledge/reset", response_model=KnowledgeResetResponse)
    def reset(request: Request) -> KnowledgeResetResponse:
        request.app.state.knowledge.reset()
        return KnowledgeResetResponse()

    @app.post("/v1/knowledge/search", response_model=KnowledgeSearchResponse)
    def search(
        body: KnowledgeSearchRequest, request: Request
    ) -> KnowledgeSearchResponse:
        hits = request.app.state.knowledge.search(body)
        return KnowledgeSearchResponse(hits=hits)

    return app


app = create_app()
