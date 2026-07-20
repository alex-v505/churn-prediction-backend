from __future__ import annotations

import os

import pandas as pd
import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("API_KEY", "test-api-key")

from churn_backend.data.preprocessing import clean_dataset, split_features_target  # noqa: E402
from churn_backend.ml.predict import ModelMetadata, PredictionResult  # noqa: E402
from churn_backend.ml.train import build_model_pipeline  # noqa: E402
from churn_backend.services import analytics_service, customer_service, model_service  # noqa: E402

VALID_HEADERS = {"X-API-Key": "test-api-key"}


def _raw_row(i: int, tenure: int, monthly: float, total, churn: str) -> dict:
    return {
        "customerID": f"TEST-{i:04d}",
        "gender": "Female" if i % 2 == 0 else "Male",
        "SeniorCitizen": i % 2,
        "Partner": "Yes" if i % 3 == 0 else "No",
        "Dependents": "No",
        "tenure": tenure,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic" if i % 2 == 0 else "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes" if i % 4 == 0 else "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": ["Month-to-month", "One year", "Two year"][i % 3],
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": monthly,
        "TotalCharges": total,
        "Churn": churn,
    }


@pytest.fixture
def raw_customer_df() -> pd.DataFrame:
    """A small synthetic dataset that mirrors the raw Telco Customer Churn schema,
    including a blank ``TotalCharges`` row for a brand-new (tenure == 0) customer.
    """
    rows = [_raw_row(0, tenure=0, monthly=45.0, total=" ", churn="No")]
    for i in range(1, 40):
        tenure = (i * 3) % 60 + 1
        monthly = 20.0 + i * 1.5
        total = round(monthly * tenure, 2)
        churn = "Yes" if i % 3 == 0 else "No"
        rows.append(_raw_row(i, tenure=tenure, monthly=monthly, total=total, churn=churn))
    return pd.DataFrame(rows)


@pytest.fixture
def clean_customer_df(raw_customer_df: pd.DataFrame) -> pd.DataFrame:
    return clean_dataset(raw_customer_df)


@pytest.fixture
def fitted_pipeline_and_metadata(clean_customer_df: pd.DataFrame):
    X, y = split_features_target(clean_customer_df)
    pipeline = build_model_pipeline()
    pipeline.fit(X, y)
    metadata = ModelMetadata(
        model_version="test-0.0.1",
        trained_at="2026-01-01T00:00:00+00:00",
        algorithm="GradientBoostingClassifier",
        metrics={"roc_auc": 0.9, "f1_score": 0.8},
        feature_columns=list(X.columns),
    )
    return pipeline, metadata


@pytest.fixture
def sample_prediction_result() -> PredictionResult:
    return PredictionResult(churn_probability=0.82, churn_prediction=True, risk_tier="high")


@pytest.fixture
def client(monkeypatch, clean_customer_df: pd.DataFrame, fitted_pipeline_and_metadata):
    """A TestClient wired to a synthetic dataset and a pipeline trained on it,
    so the whole API surface is exercisable without touching real data or a
    real trained model on disk.
    """
    pipeline, metadata = fitted_pipeline_and_metadata

    monkeypatch.setattr(customer_service, "load_processed_dataset", lambda: clean_customer_df)
    customer_service.refresh_cache()

    monkeypatch.setattr(analytics_service, "load_processed_dataset", lambda: clean_customer_df)
    analytics_service.refresh_cache()

    monkeypatch.setattr(model_service, "load_pipeline", lambda: pipeline)
    monkeypatch.setattr(model_service, "load_metadata", lambda: metadata)
    model_service._get_pipeline.cache_clear()
    model_service._get_metadata.cache_clear()

    from churn_backend.api.main import app

    with TestClient(app) as test_client:
        yield test_client

    customer_service.refresh_cache()
    analytics_service.refresh_cache()
    model_service._get_pipeline.cache_clear()
    model_service._get_metadata.cache_clear()
