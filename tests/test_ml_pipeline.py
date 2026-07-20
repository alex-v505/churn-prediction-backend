from __future__ import annotations

import pandas as pd
import pytest

from churn_backend.data.preprocessing import split_features_target
from churn_backend.ml.evaluate import evaluate_model
from churn_backend.ml.predict import predict_one
from churn_backend.ml.train import train_test_split_data


def test_fitted_pipeline_predicts_probabilities_in_range(
    fitted_pipeline_and_metadata, clean_customer_df: pd.DataFrame
) -> None:
    pipeline, _ = fitted_pipeline_and_metadata
    X, _ = split_features_target(clean_customer_df)

    probabilities = pipeline.predict_proba(X)[:, 1]

    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()


def test_evaluate_model_returns_expected_keys(
    fitted_pipeline_and_metadata, clean_customer_df: pd.DataFrame
) -> None:
    pipeline, _ = fitted_pipeline_and_metadata
    X, y = split_features_target(clean_customer_df)
    _, X_test, _, y_test = train_test_split_data(X, y, test_size=0.3)

    metrics = evaluate_model(pipeline, X_test, y_test)

    assert {"accuracy", "precision", "recall", "f1_score", "roc_auc", "confusion_matrix"} <= set(
        metrics.keys()
    )
    assert 0 <= metrics["accuracy"] <= 1


def test_predict_one_returns_consistent_result(
    fitted_pipeline_and_metadata, clean_customer_df: pd.DataFrame
) -> None:
    pipeline, _ = fitted_pipeline_and_metadata
    X, _ = split_features_target(clean_customer_df)
    features = X.iloc[0].to_dict()

    result = predict_one(pipeline, features)

    assert 0.0 <= result.churn_probability <= 1.0
    assert result.churn_prediction == (result.churn_probability >= 0.5)
    assert result.risk_tier in {"low", "medium", "high"}


def test_predict_one_raises_on_missing_feature(fitted_pipeline_and_metadata) -> None:
    pipeline, _ = fitted_pipeline_and_metadata

    with pytest.raises(ValueError, match="Missing required feature"):
        predict_one(pipeline, {"tenure": 5})
