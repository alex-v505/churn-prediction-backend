"""Dashboard-oriented analytics endpoints: aggregate views over the customer
base and over the model's own feature importances.

Everything here is read-only and derived from the same processed dataset and
trained pipeline the rest of the API uses -- there's no separate analytics
store to keep in sync.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from churn_backend.api.deps import require_api_key
from churn_backend.api.schemas import (
    AnalyticsDimension,
    AtRiskCustomerItem,
    AtRiskCustomersResponse,
    DimensionBreakdownItem,
    DimensionBreakdownResponse,
    FeatureImportanceItem,
    FeatureImportanceResponse,
    MonthlyChargesBinItem,
    MonthlyChargesDistributionResponse,
    TenureBucketItem,
    TenureDistributionResponse,
)
from churn_backend.services import analytics_service, model_service

router = APIRouter(prefix="/analytics", tags=["analytics"], dependencies=[Depends(require_api_key)])


@router.get("/churn-by-dimension", response_model=DimensionBreakdownResponse)
def churn_by_dimension(dimension: AnalyticsDimension = Query(...)) -> DimensionBreakdownResponse:
    items = analytics_service.churn_by_dimension(dimension)
    return DimensionBreakdownResponse(
        dimension=dimension,
        items=[DimensionBreakdownItem(**item) for item in items],
    )


@router.get("/tenure-distribution", response_model=TenureDistributionResponse)
def tenure_distribution(
    bucket_size: int = Query(default=12, ge=1, le=72),
) -> TenureDistributionResponse:
    items = analytics_service.tenure_distribution(bucket_size=bucket_size)
    return TenureDistributionResponse(items=[TenureBucketItem(**item) for item in items])


@router.get("/monthly-charges-distribution", response_model=MonthlyChargesDistributionResponse)
def monthly_charges_distribution(
    bins: int = Query(default=10, ge=2, le=50),
) -> MonthlyChargesDistributionResponse:
    items = analytics_service.monthly_charges_histogram(bins=bins)
    return MonthlyChargesDistributionResponse(
        items=[MonthlyChargesBinItem(**item) for item in items]
    )


@router.get("/feature-importance", response_model=FeatureImportanceResponse)
def feature_importance(
    top_n: int = Query(default=15, ge=1, le=50),
) -> FeatureImportanceResponse:
    metadata = model_service.get_model_info()
    items = analytics_service.feature_importance(top_n=top_n)
    return FeatureImportanceResponse(
        model_version=metadata.model_version,
        items=[FeatureImportanceItem(**item) for item in items],
    )


@router.get("/at-risk-customers", response_model=AtRiskCustomersResponse)
def at_risk_customers(
    limit: int = Query(default=20, ge=1, le=200),
) -> AtRiskCustomersResponse:
    items = analytics_service.top_at_risk_customers(limit=limit)
    return AtRiskCustomersResponse(items=[AtRiskCustomerItem(**item) for item in items])
