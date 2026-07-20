"""Data cleaning and validation for the Telco Customer Churn dataset.

This module encapsulates every business rule needed to go from the raw CSV
(as published by the source) to an analysis-ready, feature-ready DataFrame:

1. Type coercion (``TotalCharges`` ships as a string with blank values).
2. Missing-value handling.
3. De-duplication and identifier hygiene.
4. Target encoding (``Churn``: Yes/No -> 1/0).
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from churn_backend.core.config import get_settings

logger = logging.getLogger(__name__)

TARGET_COLUMN = "Churn"
ID_COLUMN = "customerID"

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Apply all cleaning rules and return a tidy, model-ready DataFrame.

    The incoming ``df`` is expected to have the raw column layout of the
    Telco Customer Churn dataset (see :mod:`churn_backend.data.loader`).
    """
    df = df.copy()

    df = _drop_duplicates(df)
    df = _coerce_total_charges(df)
    df = _encode_target(df)
    df = _normalize_senior_citizen(df)

    missing_before = df[FEATURE_COLUMNS + [TARGET_COLUMN]].isna().sum().sum()
    if missing_before:
        logger.warning(
            "Found %d residual missing values after cleaning; dropping rows.", missing_before
        )
        df = df.dropna(subset=FEATURE_COLUMNS + [TARGET_COLUMN])

    df = df.reset_index(drop=True)
    return df


def _drop_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.drop_duplicates(subset=ID_COLUMN, keep="first")
    dropped = before - len(df)
    if dropped:
        logger.info("Dropped %d duplicate customer records.", dropped)
    return df


def _coerce_total_charges(df: pd.DataFrame) -> pd.DataFrame:
    """``TotalCharges`` is stored as a string and contains blanks for
    customers with ``tenure == 0`` (i.e. brand-new customers who have not
    been billed yet). We coerce to numeric and impute those as 0.0, which is
    the correct value given they have generated no charges so far.
    """
    total_charges = pd.to_numeric(df["TotalCharges"], errors="coerce")
    blank_mask = total_charges.isna()
    if blank_mask.any():
        logger.info(
            "Imputing %d blank TotalCharges values (new customers, tenure == 0) with 0.0.",
            int(blank_mask.sum()),
        )
        total_charges = total_charges.where(~blank_mask, 0.0)
    df["TotalCharges"] = total_charges.astype("float64")
    return df


def _encode_target(df: pd.DataFrame) -> pd.DataFrame:
    if pd.api.types.is_numeric_dtype(df[TARGET_COLUMN]):
        return df
    mapping = {"Yes": 1, "No": 0}
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).map(mapping).astype("int64")
    return df


def _normalize_senior_citizen(df: pd.DataFrame) -> pd.DataFrame:
    """Keep SeniorCitizen as an int (0/1) flag; it is already binary in the
    source data, this guards against future upstream schema drift.
    """
    df["SeniorCitizen"] = df["SeniorCitizen"].astype("int64")
    return df


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return (X, y) ready to be fed into the feature engineering pipeline."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def save_processed_dataset(df: pd.DataFrame, path: str | Path | None = None) -> Path:
    settings = get_settings()
    out_path = Path(path) if path else settings.processed_data_full_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    logger.info("Saved processed dataset to %s (%d rows).", out_path, len(df))
    return out_path
