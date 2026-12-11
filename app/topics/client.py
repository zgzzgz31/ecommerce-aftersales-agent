"""Strict, model-bound HTTP boundary for the local topic runtime."""

import httpx
from pydantic import ValidationError

from app.topics.schemas import TopicClassificationRequest, TopicClassificationResponse
from app.topics.taxonomy import load_taxonomy


class TopicServiceError(RuntimeError):
    """The runtime failed or returned an unusable classification batch."""


class TopicClient:
    def __init__(self, url: str, timeout_seconds: float = 30, *, http_client: httpx.AsyncClient | None = None):
        self.url = url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self._http_client = http_client

    async def _request(self, method: str, path: str, **kwargs) -> dict:
        try:
            if self._http_client is None:
                async with httpx.AsyncClient(timeout=self.timeout_seconds) as http:
                    response = await http.request(method, self.url + path, **kwargs)
            else:
                response = await self._http_client.request(method, self.url + path, **kwargs)
            response.raise_for_status()
            body = response.json()
            if not isinstance(body, dict):
                raise ValueError("Response is not an object")
            return body
        except (httpx.HTTPError, ValueError) as error:
            raise TopicServiceError(type(error).__name__) from None

    async def health(self) -> dict:
        return await self._request("GET", "/health")

    async def classify(self, items: list[dict], *, expected_model_id: str) -> dict:
        try:
            request = TopicClassificationRequest.model_validate({"items": items})
        except ValidationError:
            raise TopicServiceError("InvalidTopicRequest") from None
        body = await self._request("POST", "/v1/topics/classify", json=request.model_dump())
        try:
            response = TopicClassificationResponse.model_validate(body)
        except ValidationError:
            raise TopicServiceError("InvalidTopicResponse") from None
        if response.model_id != expected_model_id or [item.question_id for item in response.items] != [
            item.question_id for item in request.items
        ] or response.taxonomy_version != load_taxonomy().version:
            raise TopicServiceError("TopicResponseIdentityMismatch")
        return response.model_dump()
