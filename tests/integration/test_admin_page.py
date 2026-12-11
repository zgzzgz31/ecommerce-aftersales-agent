import pytest
from httpx import ASGITransport, AsyncClient


@pytest.mark.asyncio
async def test_admin_page_is_served_without_exposing_admin_credentials():
    from main import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/admin")
        script = await client.get('/static/admin.js')

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "MewHelp" in response.text
    assert 'admin.js?v=' in response.text
    assert script.status_code == 200
    assert "X-Admin-Token" in script.text
    assert "localStorage" not in response.text
    assert "sessionStorage" not in response.text
    assert 'localStorage' not in script.text
    assert 'sessionStorage' not in script.text
