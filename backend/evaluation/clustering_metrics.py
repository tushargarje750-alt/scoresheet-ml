"""
evaluation/clustering_metrics.py — Evaluates clustering quality.
Currently uses Silhouette Score (higher = better, range [-1, 1]).
"""

import numpy as np
from sklearn.metrics import silhouette_score


def evaluate_clustering(X, labels) -> dict:
    """
    Parameters
    ----------
    X      : scaled feature matrix
    labels : cluster label array from fit()

    Returns
    -------
    {"silhouette_score": float}
    """
    # One cluster only (near-identical rows) has no separation to measure
    score = silhouette_score(X, labels) if len(np.unique(labels)) > 1 else 0.0
    return {"silhouette_score": round(float(score), 4)}
