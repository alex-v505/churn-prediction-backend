"""Data-retrieval endpoints backed by the cleaned customer dataset.

Intended to be consumed by the separate frontend project to list/inspect
customers and build churn dashboards.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status

from churn_backend.api.deps import require_api_key
from churn_backend.api.schemas import ChurnSummaryResponse, CustomerListResponse, CustomerRecord
from churn_backend.services import customer_service
from churn_backend.services.customer_service import CustomerNotFoundError

router = APIRouter(prefix="/customers", tags=["customers"], dependencies=[Depends(require_api_key)])


@router.get("", response_model=CustomerListResponse)
def list_customers(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=25, ge=1, le=200),
    contract: str | None = Query(default=None, description="Filter by contract type"),
    internet_service: str | None = Query(
        default=None, description="Filter by internet service type"
    ),
    churn: int | None = Query(default=None, ge=0, le=1, description="Filter by churn label (0/1)"),
) -> CustomerListResponse:
    items, total = customer_service.list_customers(
        page=page,
        page_size=page_size,
        contract=contract,
        internet_service=internet_service,
        churn=churn,
    )
    return CustomerListResponse(
        total=total,
        page=page,
        page_size=page_size,
        items=[CustomerRecord(**item) for item in items],
    )


@router.get("/summary", response_model=ChurnSummaryResponse)
def churn_summary() -> ChurnSummaryResponse:
    return ChurnSummaryResponse(**customer_service.get_summary())


@router.get("/{customer_id}", response_model=CustomerRecord)
def get_customer(customer_id: str) -> CustomerRecord:
    try:
        record = customer_service.get_customer(customer_id)
    except CustomerNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return CustomerRecord(**record)
