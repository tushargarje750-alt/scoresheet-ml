"""
data/loader.py — Loads any CSV file into a Dataset ready for modelling.

Handles:
  - Discrete targets (text, whole or decimal) → integer class codes
  - Continuous targets                        → quantile classes (Low / Medium / High)
  - Columns that carry no usable signal       → dropped, with a note for the user

Categorical features are left as text here. They are one-hot encoded inside the
cross-validation pipeline so each fold only learns from its own training rows.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

from config import CV_FOLDS, MAX_CLASSIFICATION_UNIQUE


class DatasetError(ValueError):
    """The uploaded dataset cannot be analysed. The message is safe to show to users."""


@dataclass
class Dataset:
    X: pd.DataFrame            # usable features, numeric or text
    y: np.ndarray              # integer class codes
    df: pd.DataFrame           # the raw table, target included
    target_col: str
    notes: list[str] = field(default_factory=list)  # what was changed before modelling


# =============================================================================
# READING
# =============================================================================

def _read_csv(file_path: str) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            df = pd.read_csv(file_path, encoding=encoding)
            if len(df.columns) == 1:
                # One column usually means another delimiter, such as Excel's ";"
                for delimiter in (";", "\t"):
                    if delimiter in str(df.columns[0]):
                        df = pd.read_csv(file_path, encoding=encoding, sep=delimiter)
                        break
            break
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError as exc:
            raise DatasetError("The file is empty.") from exc
        except pd.errors.ParserError as exc:
            raise DatasetError("The file is not a valid CSV. Check that every row has the same number of columns.") from exc

    stripped = [str(c).strip() for c in df.columns]
    if len(set(stripped)) == len(stripped):
        df.columns = stripped
    return df


# =============================================================================
# TARGET
# =============================================================================

def _bin_continuous(series: pd.Series) -> tuple[np.ndarray, str]:
    """Group a continuous target into equal-frequency classes: 3 if possible, else 2."""
    codes, edges = pd.qcut(series, q=3, labels=False, retbins=True, duplicates="drop")
    if codes.nunique() == 3:
        return codes.to_numpy(dtype=int), (
            f"Low (up to {edges[1]:.4g}), Medium (up to {edges[2]:.4g}) and High"
        )
    # Heavily repeated values, such as many zeros: split around the median
    median = series.median()
    high = series > median if (series > median).any() else series >= median
    return high.to_numpy(dtype=int), f"two groups split at the median ({median:.4g})"


def _encode_target(series: pd.Series) -> tuple[np.ndarray, str | None]:
    numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    n_unique = series.nunique()
    if numeric and n_unique > MAX_CLASSIFICATION_UNIQUE:
        y, groups = _bin_continuous(series)
        return y, (
            f"The target has {n_unique} different numeric values, so it was grouped into {groups}. "
            "Scores measure how well models predict the group, not the exact value."
        )
    values = series if numeric else series.astype(str)
    return LabelEncoder().fit_transform(values), None


# =============================================================================
# FEATURES
# =============================================================================

def _is_row_identifier(series: pd.Series) -> bool:
    """True for a 0,1,2… row index, or text that is different on every row."""
    if len(series) <= MAX_CLASSIFICATION_UNIQUE or series.nunique() != len(series):
        return False
    if pd.api.types.is_integer_dtype(series):
        return bool((series.diff().iloc[1:] == 1).all())
    return not pd.api.types.is_numeric_dtype(series)


def _select_features(X: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    notes = []
    constant = [c for c in X.columns if X[c].nunique() < 2]
    identifiers = [c for c in X.columns if c not in constant and _is_row_identifier(X[c])]
    if constant:
        notes.append("Left out because the value never changes: " + ", ".join(constant) + ".")
    if identifiers:
        notes.append("Left out because every row has its own value, like an ID: " + ", ".join(identifiers) + ".")

    X = X.drop(columns=constant + identifiers)
    if X.empty:
        raise DatasetError("Include at least one feature with repeated or measured values. Constant and ID columns are ignored.")

    # True/False columns behave as numbers; everything else non-numeric is text
    for col in X.columns:
        if pd.api.types.is_bool_dtype(X[col]):
            X[col] = X[col].astype(int)
        elif not pd.api.types.is_numeric_dtype(X[col]):
            X[col] = X[col].astype(object).where(X[col].notna(), "missing").astype(str)
    return X, notes


# =============================================================================
# PUBLIC FUNCTIONS
# =============================================================================

def prepare_dataset(df: pd.DataFrame, target_col: str | None = None) -> Dataset:
    """Validate a raw table and split it into features and class codes."""
    if df.empty or len(df.columns) < 2:
        raise DatasetError("Include a header, at least one feature, a target and data rows.")
    target_col = target_col.strip() if target_col else str(df.columns[-1])
    if target_col not in df.columns:
        raise DatasetError("Target column not found. Check the spelling and capitalization.")
    if df[target_col].isna().any():
        raise DatasetError("Fill or remove rows with missing target values.")
    if np.isinf(df.select_dtypes(include=[np.number]).to_numpy(dtype=float)).any():
        raise DatasetError("Replace infinite values before uploading.")

    y, target_note = _encode_target(df[target_col])
    counts = np.bincount(y)
    if len(counts) < 2 or counts.min() < CV_FOLDS:
        raise DatasetError(f"Use at least two target classes with {CV_FOLDS} examples each for cross-validation.")

    X, notes = _select_features(df.drop(columns=[target_col]))
    if target_note:
        notes.insert(0, target_note)
    return Dataset(X=X, y=y, df=df, target_col=target_col, notes=notes)


def load_csv(file_path: str, target_col: str | None = None) -> Dataset:
    """Load a CSV from disk. The last column is the target unless one is named."""
    df = _read_csv(file_path)
    print(f"Loaded: {file_path}  |  Shape: {df.shape}")
    return prepare_dataset(df, target_col)


def load_builtin_breast_cancer() -> Dataset:
    """Fallback built-in dataset for quick testing."""
    from sklearn.datasets import load_breast_cancer
    df = load_breast_cancer(as_frame=True).frame
    print("Loaded built-in: breast_cancer  |  Shape:", df.shape)
    return prepare_dataset(df, "target")
