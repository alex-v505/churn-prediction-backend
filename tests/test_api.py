from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from churn_backend.services import customer_service, model_service

API_KEY = "test-api-key"
VALID_HEADERS = {"X-API-Key": API_KEY}


@pytest.fixture
def client(monkeypatch, clean_customer_df: pd.DataFrame, fitted_pipeline_and_metadata):
    pipeline, metadata = fitted_pipeline_and_metadata

    monkeypatch.setattr(customer_service, "load_processed_dataset", lambda: clean_customer_df)
    customer_service.refresh_cache()

    monkeypatch.setattr(model_service, "load_pipeline", lambda: pipeline)
    monkeypatch.setattr(model_service, "load_metadata", lambda: metadata)
    model_service._get_pipeline.cache_clear()
    model_service._get_metadata.cache_clear()

    from churn_backend.api.main import app

    with TestClient(app) as test_client:
        yield test_client

    customer_service.refresh_cache()
    model_service._get_pipeline.cache_clear()
    model_service._get_metadata.cache_clear()


def test_health_check_does_not_require_api_key(client: TestClient) -> None:
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_customers_endpoint_requires_api_key(client: TestClient) -> None:
    response = client.get("/api/v1/customers")

    assert response.status_code == 401


def test_list_customers_paginates(client: TestClient) -> None:
    response = client.get("/api/v1/customers?page=1&page_size=5", headers=VALID_HEADERS)

    assert response.status_code == 200
    body = response.json()
    assert body["page"] == 1
    assert body["page_size"] == 5
    assert len(body["items"]) == 5
    assert body["total"] == 40


def test_get_customer_by_id(client: TestClient) -> None:
    response = client.get("/api/v1/customers/TEST-0001", headers=VALID_HEADERS)

    assert response.status_code == 200
    assert response.json()["customerID"] == "TEST-0001"


def test_get_unknown_customer_returns_404(client: TestClient) -> None:
    response = client.get("/api/v1/customers/DOES-NOT-EXIST", headers=VALID_HEADERS)

    assert response.status_code == 404


def test_churn_summary(client: TestClient) -> None:
    response = client.get("/api/v1/customers/summary", headers=VALID_HEADERS)

    assert response.status_code == 200
    body = response.json()
    assert body["total_customers"] == 40
    assert 0 <= body["churn_rate"] <= 1


def test_predict_churn_for_valid_payload(client: TestClient) -> None:
    payload = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "No",
        "MultipleLines": "No phone service",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 29.85,
        "TotalCharges": 29.85,
    }

    response = client.post("/api/v1/predictions/churn", json=payload, headers=VALID_HEADERS)

    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["risk_tier"] in {"low", "medium", "high"}


def test_predict_churn_rejects_invalid_category(client: TestClient) -> None:
    payload = {
        "gender": "Unknown",  # invalid enum value
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "No",
        "MultipleLines": "No phone service",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 29.85,
        "TotalCharges": 29.85,
    }

    response = client.post("/api/v1/predictions/churn", json=payload, headers=VALID_HEADERS)

    assert response.status_code == 422


def test_predict_for_existing_customer(client: TestClient) -> None:
    response = client.get(
        "/api/v1/predictions/customers/TEST-0002", headers=VALID_HEADERS
    )

    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["churn_probability"] <= 1
