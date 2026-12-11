import pytest
from fastapi import HTTPException
from starlette.requests import Request


def make_request(headers=None, query_string=b"", body=b""):
    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/api/admin/reviews/1/approve",
            "headers": [(key.lower().encode(), value.encode()) for key, value in (headers or {}).items()],
            "query_string": query_string,
            "server": ("testserver", 80),
            "client": ("testclient", 123),
            "scheme": "http",
        },
        receive,
    )


@pytest.mark.asyncio
async def test_admin_auth_fails_closed_and_only_accepts_matching_header(monkeypatch):
    from app.api.admin_auth import require_admin_token
    from app.config import settings

    monkeypatch.setattr(settings, "admin_token", None, raising=False)
    with pytest.raises(HTTPException) as missing_config:
        await require_admin_token(make_request(headers={"X-Admin-Token": "secret"}))
    assert missing_config.value.status_code == 503

    monkeypatch.setattr(settings, "admin_token", "secret", raising=False)
    for request in (
        make_request(),
        make_request(headers={"X-Admin-Token": "wrong"}),
        make_request(query_string=b"admin_token=secret"),
        make_request(headers={"Content-Type": "application/json"}, body=b'{"admin_token":"secret"}'),
    ):
        with pytest.raises(HTTPException) as denied:
            await require_admin_token(request)
        assert denied.value.status_code == 401

    assert await require_admin_token(make_request(headers={"X-Admin-Token": "secret"})) is None
