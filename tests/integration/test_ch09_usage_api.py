import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient


@pytest.mark.asyncio
async def test_usage_route_is_admin_protected_and_does_not_expose_provider_credentials(monkeypatch):
    from app.api.admin_routes import router
    from app.config import settings

    monkeypatch.setattr(settings, "admin_token", "operator-secret")
    monkeypatch.setattr(settings, "langfuse_public_key", "provider-public-key")
    monkeypatch.setattr(settings, "langfuse_secret_key", "provider-secret-key")
    app = FastAPI()
    app.include_router(router)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        denied = await client.get(
            "/api/admin/usage?from=2026-10-01T00:00:00Z&to=2026-10-02T00:00:00Z"
        )
        allowed = await client.get(
            "/api/admin/usage?from=2026-10-01T00:00:00Z&to=2026-10-02T00:00:00Z",
            headers={"X-Admin-Token": "operator-secret"},
        )

    assert denied.status_code == 401
    assert allowed.status_code == 503
    assert "provider-public-key" not in allowed.text
    assert "provider-secret-key" not in allowed.text
    assert allowed.json()["status"] == "unavailable"


@pytest.mark.asyncio
async def test_usage_route_rejects_invalid_and_unsupported_date_ranges(monkeypatch):
    from app.api.admin_routes import router
    from app.config import settings

    monkeypatch.setattr(settings, "admin_token", "operator-secret")
    app = FastAPI()
    app.include_router(router)
    headers = {"X-Admin-Token": "operator-secret"}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        invalid = await client.get("/api/admin/usage?from=not-a-date&to=2026-10-02T00:00:00Z", headers=headers)
        inverted = await client.get("/api/admin/usage?from=2026-10-02T00:00:00Z&to=2026-10-01T00:00:00Z", headers=headers)
        overlong = await client.get("/api/admin/usage?from=2026-09-01T00:00:00Z&to=2026-10-03T00:00:00Z", headers=headers)

    assert invalid.status_code == 422
    assert inverted.status_code == 422
    assert overlong.status_code == 422
