import httpx

from knowledge_runtime.schemas import (
    EmbeddingResponse,
    KnowledgeDeleteResponse,
    KnowledgeResetResponse,
    KnowledgeSearchRequest,
    KnowledgeSearchResponse,
    KnowledgeUpsertItem,
    KnowledgeUpsertResponse,
    SearchHit,
)


class KnowledgeRuntimeUnavailable(RuntimeError):
    """The retrieval runtime could not serve a request."""


class KnowledgeRuntimeClient:
    def __init__(self, base_url: str, timeout: float, client: httpx.AsyncClient | None = None):
        self._owned = client is None
        self._client = client or httpx.AsyncClient(base_url=base_url, timeout=timeout)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        if self._owned:
            await self._client.aclose()

    async def embed(self, texts: list[str]) -> EmbeddingResponse:
        response = await self._client.post("/v1/embeddings", json={"texts": texts})
        response.raise_for_status()
        return EmbeddingResponse.model_validate(response.json())

    async def upsert(self, items: list[KnowledgeUpsertItem]) -> list[int]:
        response = await self._client.post(
            "/v1/knowledge/upsert",
            json={"items": [item.model_dump() for item in items]},
        )
        response.raise_for_status()
        return KnowledgeUpsertResponse.model_validate(response.json()).ids

    async def delete(self, ids: list[int]) -> int:
        response = await self._client.post(
            "/v1/knowledge/delete", json={"ids": ids}
        )
        response.raise_for_status()
        return KnowledgeDeleteResponse.model_validate(response.json()).delete_count

    async def reset(self) -> None:
        response = await self._client.post("/v1/knowledge/reset")
        response.raise_for_status()
        KnowledgeResetResponse.model_validate(response.json())

    async def search(self, request: KnowledgeSearchRequest) -> list[SearchHit]:
        try:
            response = await self._client.post(
                "/v1/knowledge/search", json=request.model_dump()
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code >= 500:
                raise KnowledgeRuntimeUnavailable("knowledge runtime returned 5xx") from exc
            raise
        except httpx.TransportError as exc:
            raise KnowledgeRuntimeUnavailable("knowledge runtime transport failed") from exc
        return KnowledgeSearchResponse.model_validate(response.json()).hits
