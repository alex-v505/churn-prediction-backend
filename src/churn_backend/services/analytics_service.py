"""Aggregate views over the customer base, purpose-built for dashboard widgets.

Everything here reads from the same processed dataset as
:mod:`churn_backend.services.customer_service` and, where a prediction is
involved, the same pipeline as :mod:`churn_backend.services.model_service` --
this module only adds the aggregation/grouping logic on top.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from churn_backend.data.loader import load_processed_dataset
from churn_backend.ml.predict import risk_tier_from_probability
from churn_backend.services import model_service

# Categorical columns it makes sense to slice churn rate by on a dashboard.
# Kept as an explicit allow-list rather than accepting an arbitrary column name,
# since this value comes straight from a query parameter.
ALLOWED_DIMENSIONS = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PaperlessBilling",
    "MultipleLines",
    "gender",
]


class UnknownDimensionError(ValueError):
    """Raised when a caller asks to break churn down by a column we don't allow."""


@lru_cache
def _load_dataset() -> pd.DataFrame:
    return load_processed_dataset()


def refresh_cache() -> None:
    _load_dataset.cache_clear()


def churn_by_dimension(dimension: str) -> list[dict]:
    if dimension not in ALLOWED_DIMENSIONS:
        raise UnknownDimensionError(
            f"Unsupported dimension '{dimension}'. Allowed: {ALLOWED_DIMENSIONS}"
        )

    df = _load_dataset()
    grouped = df.groupby(dimension, observed=True)["Churn"].agg(["mean", "count"])

    return [
        {
            "category": str(category),
            "customer_count": int(row["count"]),
            "churn_rate": round(float(row["mean"]), 4),
        }
        for category, row in grouped.iterrows()
    ]


def tenure_distribution(bucket_size: int = 12) -> list[dict]:
    df = _load_dataset()
    max_tenure = int(df["tenure"].max())
    edges = list(range(0, max_tenure + bucket_size, bucket_size))

    buckets = pd.cut(df["tenure"], bins=edges, right=False, include_lowest=True)
    grouped = df.groupby(buckets, observed=True)["Churn"].agg(["mean", "count"])

    items = []
    for interval, row in grouped.iterrows():
        if row["count"] == 0:
            continue
        items.append(
            {
                "bucket": f"{int(interval.left)}-{int(interval.right)}",
                "customer_count": int(row["count"]),
                "churn_rate": round(float(row["mean"]), 4),
            }
        )
    return items


def monthly_charges_histogram(bins: int = 10) -> list[dict]:
    df = _load_dataset()
    counts, edges = np.histogram(df["MonthlyCharges"], bins=bins)

    return [
        {
            "range_label": f"{edges[i]:.0f}-{edges[i + 1]:.0f}",
            "customer_count": int(counts[i]),
        }
        for i in range(len(counts))
    ]


def feature_importance(top_n: int = 15) -> list[dict]:
    ranked = model_service.get_feature_importance(top_n=top_n)
    return [{"feature": name, "importance": value} for name, value in ranked]


def top_at_risk_customers(limit: int = 20) -> list[dict]:
    df = _load_dataset()
    probabilities = model_service.score_dataframe(df)

    scored = df.assign(churn_probability=probabilities).sort_values(
        "churn_probability", ascending=False
    )
    top = scored.head(limit)

    return [
        {
            "customerID": row["customerID"],
            "churn_probability": round(float(row["churn_probability"]), 4),
            "risk_tier": risk_tier_from_probability(float(row["churn_probability"])),
            "tenure": int(row["tenure"]),
            "contract": row["Contract"],
            "monthly_charges": float(row["MonthlyCharges"]),
            "actual_churn": int(row["Churn"]),
        }
        for _, row in top.iterrows()
    ]
