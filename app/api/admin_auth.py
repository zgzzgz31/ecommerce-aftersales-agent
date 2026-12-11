"""Authentication for operator-only API endpoints."""

import hmac

from fastapi import HTTPException, Request

from app.config import settings


async def require_admin_token(request: Request) -> None:
    expected = settings.admin_token
    if not isinstance(expected, str) or not expected.strip():
        raise HTTPException(status_code=503, detail="Admin authentication is not configured")
    supplied = request.headers.get("X-Admin-Token", "")
    if not hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(status_code=401, detail="Invalid admin token")
