"""
evaluation/classification_metrics.py — Cross-validates a classification pipeline.
Returns mean F1-macro and std across folds, plus a random-guess baseline.
"""

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

from config import BASELINE_REPEATS, CV_FOLDS, RANDOM_STATE


def _folds() -> StratifiedKFold:
    # Shuffled, because many CSVs are sorted. Seeded, so every model sees the same folds.
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def cross_validate_classifier(model, X, y) -> dict:
    """Return {"mean": float, "std": float, "all_scores": list[float]}."""
    scores = cross_val_score(model, X, y, cv=_folds(), scoring="f1_macro", error_score="raise")
    return {
        "mean":       float(np.mean(scores)),
        "std":        float(np.std(scores)),
        "all_scores": scores.tolist(),
    }


def random_guess_score(y) -> float:
    """
    Mean F1-macro of guessing labels at random in their observed proportions.
    A model that does not clearly beat this has learned nothing useful.
    """
    X = np.zeros((len(y), 1))
    return float(np.mean([
        cross_val_score(DummyClassifier(strategy="stratified", random_state=seed), X, y, cv=_folds(), scoring="f1_macro")
        for seed in range(BASELINE_REPEATS)
    ]))
