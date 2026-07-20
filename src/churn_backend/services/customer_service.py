"""Data-retrieval service: exposes the cleaned customer dataset to the API layer.

Acts as the read-only "repository" for this backend. In this portfolio project
the data source is the processed parquet file produced by the training
pipeline; swapping it for a real database later only requires changing
:func:`_load_dataset`, since callers only depend on this module's public
functions.
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from churn_backend.data.loader import load_processed_dataset


class CustomerNotFoundError(LookupError):
    """Raised when a requested customerID does not exist in the dataset."""


@lru_cache
def _load_dataset() -> pd.DataFrame:
    return load_processed_dataset()


def refresh_cache() -> None:
    """Drop the cached dataset so the next call re-reads it from disk."""
    _load_dataset.cache_clear()


def list_customers(
    page: int = 1,
    page_size: int = 25,
    contract: str | None = None,
    internet_service: str | None = None,
    churn: int | None = None,
) -> tuple[list[dict], int]:
    df = _load_dataset()

    if contract is not None:
        df = df[df["Contract"] == contract]
    if internet_service is not None:
        df = df[df["InternetService"] == internet_service]
    if churn is not None:
        df = df[df["Churn"] == churn]

    total = len(df)
    start = (page - 1) * page_size
    end = start + page_size
    page_df = df.iloc[start:end]

    return page_df.to_dict(orient="records"), total


def get_customer(customer_id: str) -> dict:
    df = _load_dataset()
    match = df[df["customerID"] == customer_id]
    if match.empty:
        raise CustomerNotFoundError(f"Customer '{customer_id}' not found.")
    return match.iloc[0].to_dict()


def get_summary() -> dict:
    df = _load_dataset()

    churn_by_contract = df.groupby("Contract", observed=True)["Churn"].mean().round(4)

    return {
        "total_customers": int(len(df)),
        "churn_rate": round(float(df["Churn"].mean()), 4),
        "average_tenure_months": round(float(df["tenure"].mean()), 2),
        "average_monthly_charges": round(float(df["MonthlyCharges"].mean()), 2),
        "churn_rate_by_contract": churn_by_contract.to_dict(),
    }
