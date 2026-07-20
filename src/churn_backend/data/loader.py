"""Data ingestion utilities.

Responsible only for reading raw/processed datasets from disk. Business rules for
cleaning the data live in :mod:`churn_backend.data.preprocessing`.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from churn_backend.core.config import get_settings

# Columns as published in the IBM Telco Customer Churn sample dataset.
RAW_DTYPES = {
    "customerID": "string",
    "gender": "category",
    "SeniorCitizen": "int64",
    "Partner": "category",
    "Dependents": "category",
    "tenure": "int64",
    "PhoneService": "category",
    "MultipleLines": "category",
    "InternetService": "category",
    "OnlineSecurity": "category",
    "OnlineBackup": "category",
    "DeviceProtection": "category",
    "TechSupport": "category",
    "StreamingTV": "category",
    "StreamingMovies": "category",
    "Contract": "category",
    "PaperlessBilling": "category",
    "PaymentMethod": "category",
    "MonthlyCharges": "float64",
    # NOTE: TotalCharges ships as a string column in the source CSV (it contains
    # blank values for customers with tenure == 0), so it is deliberately left
    # out of this dtype map and coerced explicitly during cleaning.
    "Churn": "category",
}


def load_raw_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """Load the raw Telco Customer Churn CSV exactly as published by the source."""
    settings = get_settings()
    csv_path = Path(path) if path else settings.raw_data_full_path

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {csv_path}. Run `python scripts/download_data.py` first."
        )

    dtype_map = {col: dtype for col, dtype in RAW_DTYPES.items() if dtype != "category"}
    df = pd.read_csv(csv_path, dtype=dtype_map)

    category_cols = [col for col, dtype in RAW_DTYPES.items() if dtype == "category"]
    df[category_cols] = df[category_cols].astype("category")
    return df


def load_processed_dataset(path: str | Path | None = None) -> pd.DataFrame:
    """Load the cleaned, feature-ready dataset produced by the preprocessing step."""
    settings = get_settings()
    parquet_path = Path(path) if path else settings.processed_data_full_path

    if not parquet_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {parquet_path}. "
            "Run `python scripts/train_model.py` (or the preprocessing step) first."
        )
    return pd.read_parquet(parquet_path)
