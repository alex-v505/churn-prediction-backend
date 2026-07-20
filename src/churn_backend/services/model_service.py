"""Model-consumption service: loads the trained pipeline once and scores requests."""

from __future__ import annotations

from functools import lru_cache

from sklearn.pipeline import Pipeline

from churn_backend.data.preprocessing import FEATURE_COLUMNS
from churn_backend.ml.predict import (
    ModelMetadata,
    ModelNotFoundError,
    PredictionResult,
    load_metadata,
    load_pipeline,
    predict_one,
)


@lru_cache
def _get_pipeline() -> Pipeline:
    return load_pipeline()


@lru_cache
def _get_metadata() -> ModelMetadata:
    return load_metadata()


def is_model_available() -> bool:
    try:
        _get_pipeline()
        return True
    except ModelNotFoundError:
        return False


def get_model_info() -> ModelMetadata:
    return _get_metadata()


def predict(features: dict) -> PredictionResult:
    pipeline = _get_pipeline()
    return predict_one(pipeline, features)


def predict_batch(records: list[dict]) -> list[PredictionResult]:
    pipeline = _get_pipeline()
    return [predict_one(pipeline, record) for record in records]


def features_from_customer_record(customer_record: dict) -> dict:
    """Project a full customer record (as returned by the data service, which
    also includes ``customerID`` and the ``Churn`` label) down to the feature
    subset the model expects.
    """
    return {col: customer_record[col] for col in FEATURE_COLUMNS}
