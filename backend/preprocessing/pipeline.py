"""
preprocessing/pipeline.py — Shared preprocessing for every model.

  Numeric columns → mean imputation → standard scaling
  Text columns    → one-hot encoding

Text categories have no order, so giving them the codes 0, 1, 2… would invent one
and mislead the distance-based and linear models.
"""

from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import MAX_CATEGORIES


def build_preprocessor() -> ColumnTransformer:
    """Turn a mixed numeric/text DataFrame into a dense numeric matrix."""
    return ColumnTransformer([
        ("numeric",
         make_pipeline(SimpleImputer(strategy="mean", keep_empty_features=True), StandardScaler()),
         make_column_selector(dtype_include="number")),
        ("categorical",
         OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=MAX_CATEGORIES, sparse_output=False),
         make_column_selector(dtype_exclude="number")),
    ])


def build_pipeline(model) -> Pipeline:
    """
    Wrap an sklearn estimator in: preprocessing → model.

    The estimator is cloned so the registry copy is never fitted. Keeping
    preprocessing inside the pipeline means each fold is prepared using its own
    training rows only.
    """
    return Pipeline([("preprocess", build_preprocessor()), ("model", clone(model))])
