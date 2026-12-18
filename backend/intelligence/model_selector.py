"""
intelligence/model_selector.py — Chooses which models to train and which one wins.

All models are from the course syllabus:
  KNN (Wk 5) · Naive Bayes (Wk 6) · Decision Tree (Wk 7)
  Random Forest (Wk 8) · Logistic Regression (Wk 12)
"""

from config import KNN_MAX_ROWS
from models.registry import CLASSIFICATION_MODELS


def recommend_models(num_rows: int) -> list[str]:
    """Every model is compared, except KNN on large data where prediction gets slow."""
    return [name for name in CLASSIFICATION_MODELS if name != "KNN" or num_rows <= KNN_MAX_ROWS]


def adjusted_score(metrics: dict) -> float:
    """Mean F1 − 0.5 × std. Penalises models that vary a lot across folds."""
    return metrics["mean"] - 0.5 * metrics["std"]


def rank_models(results: dict) -> list[tuple[str, dict]]:
    """Sort models by adjusted score, best first. The first one is the selected model."""
    return sorted(results.items(), key=lambda item: adjusted_score(item[1]), reverse=True)


def beats_baseline(metrics: dict, baseline: float) -> bool:
    """
    True if the model stays above random guessing even two std below its mean.
    On simulated noise, the best of several models passes this 2–5% of the time.
    One std let about 20% through.
    """
    return metrics["mean"] - 2 * metrics["std"] > baseline
