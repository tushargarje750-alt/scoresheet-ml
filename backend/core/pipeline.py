"""
core/pipeline.py — Master pipeline orchestrator (classification + clustering only).

run_pipeline() is the single entry point called by both:
  - main.py        (CLI)
  - api/routes.py  (FastAPI / frontend)
"""

import numpy as np

from agent.llm_agent import generate_agent_report
from config import CLUSTERING_MAX_ROWS, DEFAULT_N_CLUSTERS, RANDOM_STATE
from data.loader import Dataset, load_builtin_breast_cancer, load_csv
from evaluation.classification_metrics import cross_validate_classifier, random_guess_score
from evaluation.clustering_metrics import evaluate_clustering
from intelligence.dataset_analyzer import analyze_dataset
from intelligence.model_selector import adjusted_score, beats_baseline, rank_models, recommend_models
from models.clustering.hierarchical import HierarchicalModel
from models.clustering.kmeans import KMeansModel
from models.registry import CLASSIFICATION_MODELS
from preprocessing.pipeline import build_pipeline, build_preprocessor


def _heading(text: str) -> None:
    print(f"\n==============================\n {text}\n==============================")


# =============================================================================
# CLASSIFICATION ENGINE
# =============================================================================

def _run_classification(data: Dataset) -> dict:
    results = {}
    for name in recommend_models(len(data.y)):
        pipeline = build_pipeline(CLASSIFICATION_MODELS[name])
        results[name] = cross_validate_classifier(pipeline, data.X, data.y)

    ranked = rank_models(results)
    for i, (name, m) in enumerate(ranked, 1):
        print(f"  {i}. {name:<22} F1: {m['mean']:.4f}  Std: {m['std']:.4f}  Adjusted: {adjusted_score(m):.4f}")
    return dict(ranked)


# =============================================================================
# CLUSTERING ENGINE
# =============================================================================

def _run_clustering(data: Dataset) -> dict:
    X = data.X
    if len(X) > CLUSTERING_MAX_ROWS:
        X = X.sample(CLUSTERING_MAX_ROWS, random_state=RANDOM_STATE)
    X_scaled = np.asarray(build_preprocessor().fit_transform(X))

    k_eval = evaluate_clustering(X_scaled, KMeansModel(n_clusters=DEFAULT_N_CLUSTERS).fit(X_scaled))
    h_eval = evaluate_clustering(X_scaled, HierarchicalModel(n_clusters=DEFAULT_N_CLUSTERS).fit(X_scaled))
    best = "K-Means" if k_eval["silhouette_score"] >= h_eval["silhouette_score"] else "Hierarchical"

    print(f"  K-Means      Silhouette: {k_eval['silhouette_score']:.4f}")
    print(f"  Hierarchical Silhouette: {h_eval['silhouette_score']:.4f}")
    print(f"  >>> Best Clustering: {best}")

    return {
        "kmeans": k_eval, "hierarchical": h_eval, "best": best,
        "n_clusters": DEFAULT_N_CLUSTERS, "rows_used": len(X),
    }


# =============================================================================
# PUBLIC ENTRY POINT
# =============================================================================

def run_pipeline(csv_path: str | None = None, target_col: str | None = None) -> dict:
    """
    Run the full pipeline: load → analyse → classify → cluster → report.
    Returns a structured dict consumed by main.py and api/routes.py.
    """
    data = load_csv(csv_path, target_col) if csv_path else load_builtin_breast_cancer()

    _heading("DATASET ANALYSIS")
    analysis = analyze_dataset(data)
    if len(data.y) > CLUSTERING_MAX_ROWS:
        analysis["notes"].append(f"Clustering used a random sample of {CLUSTERING_MAX_ROWS:,} rows to limit memory.")
    for k, v in analysis.items():
        print(f"  {k:<20}: {v}")

    _heading("CLASSIFICATION ENGINE")
    supervised_results = _run_classification(data)
    best_model = next(iter(supervised_results))
    baseline = random_guess_score(data.y)
    better = beats_baseline(supervised_results[best_model], baseline)
    print(f"  Random-guess baseline  F1: {baseline:.4f}")
    print(f"  >>> BEST MODEL: {best_model}" + ("" if better else "  (not clearly better than guessing)"))

    _heading("CLUSTERING ENGINE")
    clustering_results = _run_clustering(data)

    results = {
        "task":               "classification",
        "analysis":           analysis,
        "supervised_results": supervised_results,
        "best_model":         best_model,
        "baseline":           {"mean": baseline, "beaten": better},
        "clustering_results": clustering_results,
    }

    _heading("ANALYSIS REPORT")
    report, source = generate_agent_report(results)
    print(report)

    return {**results, "agent_report": report, "report_source": source}
