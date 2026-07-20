from __future__ import annotations

import pandas as pd

from churn_backend.data.preprocessing import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    clean_dataset,
    split_features_target,
)


def test_clean_dataset_imputes_blank_total_charges(raw_customer_df: pd.DataFrame) -> None:
    clean_df = clean_dataset(raw_customer_df)

    new_customer = clean_df.loc[clean_df["customerID"] == "TEST-0000"].iloc[0]
    assert new_customer["tenure"] == 0
    assert new_customer["TotalCharges"] == 0.0


def test_clean_dataset_encodes_target_as_binary(raw_customer_df: pd.DataFrame) -> None:
    clean_df = clean_dataset(raw_customer_df)

    assert set(clean_df[TARGET_COLUMN].unique()) <= {0, 1}
    assert pd.api.types.is_integer_dtype(clean_df[TARGET_COLUMN])


def test_clean_dataset_drops_duplicate_customers(raw_customer_df: pd.DataFrame) -> None:
    duplicated = pd.concat([raw_customer_df, raw_customer_df.iloc[[1]]], ignore_index=True)

    clean_df = clean_dataset(duplicated)

    assert clean_df["customerID"].is_unique
    assert len(clean_df) == len(raw_customer_df)


def test_clean_dataset_has_no_missing_values(raw_customer_df: pd.DataFrame) -> None:
    clean_df = clean_dataset(raw_customer_df)

    assert clean_df[FEATURE_COLUMNS + [TARGET_COLUMN]].isna().sum().sum() == 0


def test_split_features_target_shapes(raw_customer_df: pd.DataFrame) -> None:
    clean_df = clean_dataset(raw_customer_df)
    X, y = split_features_target(clean_df)

    assert list(X.columns) == FEATURE_COLUMNS
    assert len(X) == len(y) == len(clean_df)
