import httpx
import pytest

from app.topics.client import TopicClient, TopicServiceError
from app.topics.taxonomy import load_taxonomy


def response_for(items, model_id="model-test"):
    taxonomy = load_taxonomy()
    return {"model_id": model_id, "taxonomy_version": taxonomy.version, "items": [
        {"question_id": item["question_id"], "labels": [taxonomy.labels[0]],
         "scores": {label: 0.5 for label in taxonomy.labels}, "truncated": False}
        for item in items
    ]}


@pytest.mark.asyncio
@pytest.mark.parametrize("mutate", [
    lambda body: body["items"].pop(),
    lambda body: body["items"].append(dict(body["items"][0], question_id=99)),
    lambda body: body["items"].__setitem__(1, dict(body["items"][0])),
    lambda body: body["items"][0].update(labels=["invalid"]),
    lambda body: body["items"][0]["scores"].update({next(iter(body["items"][0]["scores"])): float("nan")}),
    lambda body: body.update(model_id="wrong"),
])
async def test_rejects_incomplete_or_invalid_batch(mutate):
    items = [{"question_id": 1, "text": "first"}, {"question_id": 2, "text": "second"}]
    body = response_for(items)
    mutate(body)
    async def handler(request):
        return httpx.Response(200, json=body)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = TopicClient("http://localhost:8020", http_client=http)
        with pytest.raises(TopicServiceError):
            await client.classify(items, expected_model_id="model-test")


@pytest.mark.asyncio
async def test_http_failure_is_not_a_classification():
    async def handler(request):
        return httpx.Response(502)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        with pytest.raises(TopicServiceError):
            await TopicClient("http://localhost:8020", http_client=http).classify(
                [{"question_id": 1, "text": "first"}], expected_model_id="model-test")
