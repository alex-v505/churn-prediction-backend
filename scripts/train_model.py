"""End-to-end training entrypoint.

Pipeline:
    raw CSV -> cleaning -> processed parquet -> train/test split ->
    fit pipeline -> evaluate -> persist model artifact + metadata.

Usage:
    python scripts/train_model.py
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from churn_backend.core.logging import configure_logging  # noqa: E402
from churn_backend.data.loader import load_raw_dataset  # noqa: E402
from churn_backend.data.preprocessing import (  # noqa: E402
    FEATURE_COLUMNS,
    clean_dataset,
    save_processed_dataset,
    split_features_target,
)
from churn_backend.ml.evaluate import evaluate_model  # noqa: E402
from churn_backend.ml.predict import ModelMetadata, save_artifact  # noqa: E402
from churn_backend.ml.train import build_model_pipeline, fit, train_test_split_data  # noqa: E402

logger = logging.getLogger("train_model")


def main() -> None:
    configure_logging("INFO")

    logger.info("Step 1/5 — Loading raw dataset")
    raw_df = load_raw_dataset()

    logger.info("Step 2/5 — Cleaning dataset")
    clean_df = clean_dataset(raw_df)
    save_processed_dataset(clean_df)

    logger.info("Step 3/5 — Splitting features/target")
    X, y = split_features_target(clean_df)
    X_train, X_test, y_train, y_test = train_test_split_data(X, y)

    logger.info("Step 4/5 — Training model")
    pipeline = build_model_pipeline()
    fit(pipeline, X_train, y_train)

    logger.info("Step 5/5 — Evaluating and persisting model")
    metrics = evaluate_model(pipeline, X_test, y_test)
    logger.info("Test metrics: %s", metrics)

    metadata = ModelMetadata(
        model_version="1.0.0",
        trained_at=datetime.now(timezone.utc).isoformat(),
        algorithm="GradientBoostingClassifier",
        metrics=metrics,
        feature_columns=FEATURE_COLUMNS,
    )
    artifact_path, metadata_path = save_artifact(pipeline, metadata)

    print("\nTraining complete.")
    print(f"  Model artifact : {artifact_path}")
    print(f"  Metadata file  : {metadata_path}")
    print(f"  ROC AUC        : {metrics['roc_auc']}")
    print(f"  F1 score       : {metrics['f1_score']}")


if __name__ == "__main__":
    main()
