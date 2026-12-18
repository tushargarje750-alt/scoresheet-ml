"""
intelligence/dataset_analyzer.py — Computes dataset statistics.
"""

import pandas as pd

from config import SIZE_MEDIUM_THRESHOLD, SIZE_SMALL_THRESHOLD
from data.loader import Dataset


def analyze_dataset(data: Dataset) -> dict:
    """Return the statistics used by the model selector, the report and the dashboard."""
    X = data.df.drop(columns=[data.target_col])
    num_rows, num_cols = X.shape
    total_missing = int(X.isna().sum().sum())
    num_numeric = sum(pd.api.types.is_numeric_dtype(X[c]) for c in X.columns)

    if num_rows < SIZE_SMALL_THRESHOLD:
        size = "small"
    elif num_rows < SIZE_MEDIUM_THRESHOLD:
        size = "medium"
    else:
        size = "large"

    return {
        # Shape
        "num_rows":          num_rows,
        "num_cols":          num_cols,
        "num_features_used": data.X.shape[1],
        "size":              size,
        # Missing
        "missing_values":    total_missing,
        "missing_ratio":     round(total_missing / (num_rows * num_cols), 4),
        # Column types
        "num_numeric":       num_numeric,
        "num_categorical":   num_cols - num_numeric,
        "numeric_ratio":     round(num_numeric / num_cols, 4),
        # Target
        "target_column":     data.target_col,
        "num_classes":       int(data.y.max()) + 1,
        # What was changed before modelling
        "notes":             list(data.notes),
    }
