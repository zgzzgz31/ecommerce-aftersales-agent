import httpx
import pytest
from fastapi import FastAPI
from pydantic import ValidationError

from app.knowledge.runtime_client import (
    KnowledgeRuntimeClient,
    KnowledgeRuntimeUnavailable,
)
from knowledge_runtime.schemas import KnowledgeSearchRequest, KnowledgeUpsertItem


def _item() -> KnowledgeUpsertItem:
    return KnowledgeUpsertItem(
        id=7,
        text="category: shipping\nquestion: fees\nanswer: 8",
        category="shipping",
        content_type="manual",
        is_key_clause=False,
        section_path="shipping > fee details",
    )


def test_upsert_serializes_authoritative_metadata():
    assert _item().model_dump()["section_path"] == "shipping > fee details"


def test_search_rejects_unknown_strategy():
    with pytest.raises(ValidationError):
        KnowledgeSearchRequest(
            dense_query="fees",
            bm25_query="fees postage",
            strategy="random",
        )


@pytest.mark.asyncio
async def test_runtime_client_serializes_all_contracts():
    app = FastAPI()

    @app.post("/v1/embeddings")
    def embeddings(body: dict):
        assert body == {"texts": ["one", "two"]}
        return {"vectors": [[1.0, 0.0], [0.0, 1.0]], "dimension": 2}

    @app.post("/v1/knowledge/upsert")
    def upsert(body: dict):
        assert body == {"items": [_item().model_dump()]}
        return {"ids": [7]}

    @app.post("/v1/knowledge/search")
    def search(body: dict):
        assert body == {
            "dense_query": "fees",
            "bm25_query": "fees postage",
            "strategy": "hybrid_rerank",
            "filters": {
                "category": "shipping",
                "content_type": "manual",
                "is_key_clause": False,
            },
            "dense_limit": 50,
            "bm25_limit": 50,
            "limit": 5,
        }
        return {"hits": [{"id": 7, "score": 0.87}]}

    @app.post("/v1/knowledge/delete")
    def delete(body: dict):
        assert body == {"ids": [7, 8]}
        return {"delete_count": 2}

    @app.post("/v1/knowledge/reset")
    def reset():
        return {"status": "reset"}

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as raw:
        client = KnowledgeRuntimeClient("http://test", 3.0, client=raw)
        await client.reset()
        assert await client.delete([7, 8]) == 2
        assert (await client.embed(["one", "two"])).dimension == 2
        assert await client.upsert([_item()]) == [7]
        hits = await client.search(
            KnowledgeSearchRequest(
                dense_query="fees",
                bm25_query="fees postage",
                filters={
                    "category": "shipping",
                    "content_type": "manual",
                    "is_key_clause": False,
                },
                limit=5,
            )
        )
        assert [(hit.id, hit.score) for hit in hits] == [(7, 0.87)]


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [500, 502, 503])
async def test_search_maps_runtime_5xx_to_unavailable(status_code):
    async def fail(_request):
        return httpx.Response(status_code, json={"detail": "down"})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(fail), base_url="http://test"
    ) as raw:
        client = KnowledgeRuntimeClient("http://test", 3.0, client=raw)
        with pytest.raises(KnowledgeRuntimeUnavailable):
            await client.search(
                KnowledgeSearchRequest(dense_query="fees", bm25_query="fees")
            )


@pytest.mark.asyncio
async def test_search_maps_transport_failure_to_unavailable():
    async def fail(request):
        raise httpx.ConnectError("connection refused", request=request)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(fail), base_url="http://test"
    ) as raw:
        client = KnowledgeRuntimeClient("http://test", 3.0, client=raw)
        with pytest.raises(KnowledgeRuntimeUnavailable):
            await client.search(
                KnowledgeSearchRequest(dense_query="fees", bm25_query="fees")
            )
