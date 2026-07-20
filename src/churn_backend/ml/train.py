"""Model training: assembles the full preprocessing + estimator pipeline and fits it."""

from __future__ import annotations

import logging

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from churn_backend.features.pipeline import build_preprocessor

logger = logging.getLogger(__name__)

RANDOM_STATE = 42
TEST_SIZE = 0.2


def build_model_pipeline() -> Pipeline:
    """Full pipeline: preprocessing -> Gradient Boosting classifier.

    Gradient Boosting was chosen over a plain logistic regression because it
    captures non-linear interactions between usage/contract features (e.g.
    tenure x contract type) without manual feature crossing, while remaining
    fast enough to train and serve without a GPU.
    """
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                GradientBoostingClassifier(
                    n_estimators=200,
                    learning_rate=0.05,
                    max_depth=3,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def train_test_split_data(
    X: pd.DataFrame, y: pd.Series, test_size: float = TEST_SIZE
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    return train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )


def fit(pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    logger.info("Fitting pipeline on %d training samples.", len(X_train))
    pipeline.fit(X_train, y_train)
    return pipeline
