"""Model-consumption endpoints: score customers for churn risk."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status

from churn_backend.api.deps import require_api_key
from churn_backend.api.schemas import (
    BatchChurnPredictionItem,
    BatchChurnPredictionRequest,
    BatchChurnPredictionResponse,
    ChurnPredictionResponse,
    CustomerFeatures,
    ModelInfoResponse,
)
from churn_backend.services import customer_service, model_service
from churn_backend.services.customer_service import CustomerNotFoundError
from churn_backend.services.model_service import features_from_customer_record

router = APIRouter(
    prefix="/predictions", tags=["predictions"], dependencies=[Depends(require_api_key)]
)


@router.get("/model-info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    metadata = model_service.get_model_info()
    return ModelInfoResponse(**metadata.__dict__)


@router.post("/churn", response_model=ChurnPredictionResponse)
def predict_churn(payload: CustomerFeatures) -> ChurnPredictionResponse:
    result = model_service.predict(payload.model_dump())
    metadata = model_service.get_model_info()
    return ChurnPredictionResponse(
        churn_probability=result.churn_probability,
        churn_prediction=result.churn_prediction,
        risk_tier=result.risk_tier,
        model_version=metadata.model_version,
    )


@router.post("/churn/batch", response_model=BatchChurnPredictionResponse)
def predict_churn_batch(payload: BatchChurnPredictionRequest) -> BatchChurnPredictionResponse:
    metadata = model_service.get_model_info()
    records = [customer.model_dump() for customer in payload.customers]
    results = model_service.predict_batch(records)

    items = [
        BatchChurnPredictionItem(
            index=idx,
            churn_probability=result.churn_probability,
            churn_prediction=result.churn_prediction,
            risk_tier=result.risk_tier,
            model_version=metadata.model_version,
        )
        for idx, result in enumerate(results)
    ]
    return BatchChurnPredictionResponse(results=items)


@router.get("/customers/{customer_id}", response_model=ChurnPredictionResponse)
def predict_for_existing_customer(customer_id: str) -> ChurnPredictionResponse:
    """Convenience endpoint combining the data-retrieval and model-consumption
    services: fetch a known customer by ID and score them in one call.
    """
    try:
        record = customer_service.get_customer(customer_id)
    except CustomerNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    features = features_from_customer_record(record)
    result = model_service.predict(features)
    metadata = model_service.get_model_info()
    return ChurnPredictionResponse(
        churn_probability=result.churn_probability,
        churn_prediction=result.churn_prediction,
        risk_tier=result.risk_tier,
        model_version=metadata.model_version,
    )
