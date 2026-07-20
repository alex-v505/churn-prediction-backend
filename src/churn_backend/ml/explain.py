"""Model explainability: turns raw, one-hot-expanded feature importances back into
importances per original business column, so they're meaningful to a dashboard
consumer who has never seen the encoded feature space.
"""

from __future__ import annotations

from sklearn.pipeline import Pipeline

from churn_backend.data.preprocessing import CATEGORICAL_FEATURES


def feature_importance(pipeline: Pipeline, top_n: int = 15) -> list[tuple[str, float]]:
    """Return ``(feature_name, importance)`` pairs, aggregated back to the original
    dataset columns and sorted from most to least important.

    The fitted ``ColumnTransformer`` expands each categorical column into several
    one-hot columns (e.g. ``Contract`` -> ``Contract_One year``, ``Contract_Two
    year``, ...). We sum their individual importances back onto ``Contract`` so
    the result lines up one-to-one with the columns a caller actually sent in.
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    encoded_names = preprocessor.get_feature_names_out()
    importances = classifier.feature_importances_

    aggregated: dict[str, float] = {}
    for encoded_name, importance in zip(encoded_names, importances, strict=True):
        source_column = _source_column(encoded_name)
        aggregated[source_column] = aggregated.get(source_column, 0.0) + float(importance)

    ranked = sorted(aggregated.items(), key=lambda item: item[1], reverse=True)
    return [(name, round(value, 4)) for name, value in ranked[:top_n]]


def _source_column(encoded_name: str) -> str:
    """Map a ``ColumnTransformer``-generated name (e.g. ``numeric__tenure`` or
    ``categorical__Contract_One year``) back to the original column it came from.
    """
    _, _, column_and_category = encoded_name.partition("__")

    for categorical_column in CATEGORICAL_FEATURES:
        if column_and_category.startswith(categorical_column):
            return categorical_column

    return column_and_category
