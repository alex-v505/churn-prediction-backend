"""Feature engineering: turns cleaned raw columns into a model-ready matrix.

The transformer is a plain :class:`~sklearn.compose.ColumnTransformer` so it can
be persisted alongside the estimator inside a single :class:`~sklearn.pipeline.Pipeline`
artifact -- there is no train/serve skew because the exact same object performs
both fitting and inference.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn_backend.data.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor() -> ColumnTransformer:
    """Build the column-wise preprocessing transformer.

    - Numeric features: median imputation + standard scaling.
    - Categorical features: most-frequent imputation + one-hot encoding
      (unknown categories at inference time are ignored rather than raising,
      since the serving API may see values not present in the training split).
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )
