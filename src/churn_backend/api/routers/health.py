"""Liveness/readiness endpoint. No auth required so orchestrators can probe it."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from churn_backend.api.deps import get_app_settings
from churn_backend.api.schemas import HealthResponse
from churn_backend.core.config import Settings
from churn_backend.services.model_service import is_model_available

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(settings: Settings = Depends(get_app_settings)) -> HealthResponse:
    return HealthResponse(
        status="ok",
        app_name=settings.app_name,
        app_env=settings.app_env,
        model_loaded=is_model_available(),
    )
