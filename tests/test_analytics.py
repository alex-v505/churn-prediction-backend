from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from churn_backend.ml.explain import feature_importance
from churn_backend.services import analytics_service
from churn_backend.services.analytics_service import UnknownDimensionError
from tests.conftest import VALID_HEADERS


def test_churn_by_dimension_rejects_unknown_column(
    monkeypatch, clean_customer_df: pd.DataFrame
) -> None:
    monkeypatch.setattr(analytics_service, "load_processed_dataset", lambda: clean_customer_df)
    analytics_service.refresh_cache()

    with pytest.raises(UnknownDimensionError):
        analytics_service.churn_by_dimension("customerID")


def test_churn_by_dimension_groups_correctly(monkeypatch, clean_customer_df: pd.DataFrame) -> None:
    monkeypatch.setattr(analytics_service, "load_processed_dataset", lambda: clean_customer_df)
    analytics_service.refresh_cache()

    items = analytics_service.churn_by_dimension("Contract")

    assert sum(item["customer_count"] for item in items) == len(clean_customer_df)
    assert all(0 <= item["churn_rate"] <= 1 for item in items)


def test_tenure_distribution_covers_all_customers(
    monkeypatch, clean_customer_df: pd.DataFrame
) -> None:
    monkeypatch.setattr(analytics_service, "load_processed_dataset", lambda: clean_customer_df)
    analytics_service.refresh_cache()

    items = analytics_service.tenure_distribution(bucket_size=12)

    assert sum(item["customer_count"] for item in items) == len(clean_customer_df)


def test_feature_importance_sums_close_to_one(fitted_pipeline_and_metadata) -> None:
    pipeline, _ = fitted_pipeline_and_metadata

    ranked = feature_importance(pipeline, top_n=50)

    assert len(ranked) > 0
    total = sum(importance for _, importance in ranked)
    assert 0.9 <= total <= 1.1


def test_feature_importance_is_sorted_descending(fitted_pipeline_and_metadata) -> None:
    pipeline, _ = fitted_pipeline_and_metadata

    ranked = feature_importance(pipeline, top_n=5)
    values = [importance for _, importance in ranked]

    assert values == sorted(values, reverse=True)


def test_top_at_risk_customers_is_sorted_and_bounded(client: TestClient) -> None:
    response = client.get(
        "/api/v1/analytics/at-risk-customers?limit=5", headers=VALID_HEADERS
    )

    assert response.status_code == 200
    items = response.json()["items"]
    assert len(items) == 5
    probabilities = [item["churn_probability"] for item in items]
    assert probabilities == sorted(probabilities, reverse=True)


def test_churn_by_dimension_endpoint(client: TestClient) -> None:
    response = client.get(
        "/api/v1/analytics/churn-by-dimension?dimension=Contract", headers=VALID_HEADERS
    )

    assert response.status_code == 200
    body = response.json()
    assert body["dimension"] == "Contract"
    assert len(body["items"]) > 0


def test_churn_by_dimension_endpoint_rejects_invalid_dimension(client: TestClient) -> None:
    response = client.get(
        "/api/v1/analytics/churn-by-dimension?dimension=customerID", headers=VALID_HEADERS
    )

    assert response.status_code == 422


def test_feature_importance_endpoint(client: TestClient) -> None:
    response = client.get("/api/v1/analytics/feature-importance?top_n=5", headers=VALID_HEADERS)

    assert response.status_code == 200
    body = response.json()
    assert len(body["items"]) <= 5


def test_analytics_endpoints_require_api_key(client: TestClient) -> None:
    response = client.get("/api/v1/analytics/at-risk-customers")

    assert response.status_code == 401
