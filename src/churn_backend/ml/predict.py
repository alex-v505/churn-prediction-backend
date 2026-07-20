"""Inference utilities: load a persisted pipeline and score new customer records."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from churn_backend.core.config import get_settings
from churn_backend.data.preprocessing import FEATURE_COLUMNS

logger = logging.getLogger(__name__)


class ModelNotFoundError(RuntimeError):
    """Raised when a prediction is requested before a model has been trained/loaded."""


@dataclass(frozen=True)
class ModelMetadata:
    model_version: str
    trained_at: str
    algorithm: str
    metrics: dict
    feature_columns: list[str]

    @classmethod
    def from_dict(cls, data: dict) -> ModelMetadata:
        return cls(
            model_version=data["model_version"],
            trained_at=data["trained_at"],
            algorithm=data["algorithm"],
            metrics=data["metrics"],
            feature_columns=data["feature_columns"],
        )


RiskTier = Literal["low", "medium", "high"]


@dataclass(frozen=True)
class PredictionResult:
    churn_probability: float
    churn_prediction: bool
    risk_tier: RiskTier


def save_artifact(pipeline: Pipeline, metadata: ModelMetadata) -> tuple[Path, Path]:
    settings = get_settings()
    artifact_path = settings.model_artifact_path
    metadata_path = settings.model_metadata_path
    artifact_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(pipeline, artifact_path)
    metadata_path.write_text(json.dumps(metadata.__dict__, indent=2), encoding="utf-8")

    logger.info("Saved model artifact to %s", artifact_path)
    logger.info("Saved model metadata to %s", metadata_path)
    return artifact_path, metadata_path


def load_pipeline(path: str | Path | None = None) -> Pipeline:
    settings = get_settings()
    artifact_path = Path(path) if path else settings.model_artifact_path
    if not artifact_path.exists():
        raise ModelNotFoundError(
            f"No trained model found at {artifact_path}. Run `python scripts/train_model.py` first."
        )
    return joblib.load(artifact_path)


def load_metadata(path: str | Path | None = None) -> ModelMetadata:
    settings = get_settings()
    metadata_path = Path(path) if path else settings.model_metadata_path
    if not metadata_path.exists():
        raise ModelNotFoundError(
            f"No model metadata found at {metadata_path}. "
            "Run `python scripts/train_model.py` first."
        )
    return ModelMetadata.from_dict(json.loads(metadata_path.read_text(encoding="utf-8")))


def risk_tier_from_probability(probability: float) -> RiskTier:
    if probability >= 0.7:
        return "high"
    if probability >= 0.4:
        return "medium"
    return "low"


def predict_one(pipeline: Pipeline, features: dict) -> PredictionResult:
    """Score a single customer record (dict of raw feature values)."""
    missing = set(FEATURE_COLUMNS) - set(features.keys())
    if missing:
        raise ValueError(f"Missing required feature(s): {sorted(missing)}")

    row = pd.DataFrame([{col: features[col] for col in FEATURE_COLUMNS}])
    probability = float(pipeline.predict_proba(row)[0, 1])
    return PredictionResult(
        churn_probability=round(probability, 4),
        churn_prediction=probability >= 0.5,
        risk_tier=risk_tier_from_probability(probability),
    )


def score_dataframe(pipeline: Pipeline, df: pd.DataFrame) -> pd.Series:
    """Score every row of ``df`` (must contain at least ``FEATURE_COLUMNS``) in one
    vectorized call and return the churn probabilities, indexed like ``df``.
    """
    probabilities = pipeline.predict_proba(df[FEATURE_COLUMNS])[:, 1]
    return pd.Series(probabilities, index=df.index, name="churn_probability")
