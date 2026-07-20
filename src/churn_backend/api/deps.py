"""Shared FastAPI dependencies (auth, settings)."""

from __future__ import annotations

from fastapi import Header, HTTPException, status

from churn_backend.core.config import Settings, get_settings


def get_app_settings() -> Settings:
    return get_settings()


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Minimal API-key gate for write/inference endpoints.

    This is intentionally simple for a portfolio backend. Swap for OAuth2 /
    JWT bearer auth (e.g. via ``fastapi.security``) before handling real
    customer data in production.
    """
    settings = get_settings()
    if x_api_key != settings.api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )
