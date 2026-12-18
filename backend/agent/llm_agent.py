"""Generate reports from aggregate metrics with Groq or the local rules."""

import json
import logging
from http.client import HTTPSConnection, HTTPException

from config import GROQ_API_KEY, GROQ_MODEL

logger = logging.getLogger(__name__)


def _groq_report(prompt: str) -> str:
    request = {
        "model": GROQ_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_completion_tokens": 1500,
    }
    connection = HTTPSConnection("api.groq.com", timeout=20)
    try:
        connection.request(
            "POST", "/openai/v1/chat/completions", body=json.dumps(request),
            headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
        )
        response = connection.getresponse()
        if response.status != 200:
            logger.warning("Groq returned HTTP %s. Using local report.", response.status)
            return ""
        choice = json.load(response)["choices"][0]
        if choice.get("finish_reason") != "stop":
            return ""
        content = choice["message"]["content"]
        return content.strip() if isinstance(content, str) else ""
    finally:
        connection.close()


def _silhouette_label(score: float) -> str:
    if score >= 0.5:
        return "good"
    if score >= 0.25:
        return "moderate"
    return "weak"


def _generate_fallback_report(
    analysis: dict,
    supervised_results: dict,
    best_model: str,
    clustering_results: dict,
) -> str:
    """
    Generates a structured analysis report purely from metric values.
    Used when the Groq API is unavailable.
    """
    rows = analysis.get("num_rows", "?")
    cols = analysis.get("num_cols", "?")
    target = analysis.get("target_column", "?")
    size = analysis.get("size", "?")
    missing_ratio = analysis.get("missing_ratio", 0)
    n_classes = analysis.get("target_unique_values", "?")

    # Sort models by F1
    ranked = sorted(
        supervised_results.items(),
        key=lambda x: x[1].get("mean", 0),
        reverse=True
    )

    best_m   = supervised_results.get(best_model, {})
    best_f1  = best_m.get("mean", 0)
    best_std = best_m.get("std", 0)
    best_stability = best_f1 - 0.5 * best_std

    # Clustering
    k_score = clustering_results["kmeans"]["silhouette_score"]
    h_score = clustering_results["hierarchical"]["silhouette_score"]
    best_cluster = clustering_results["best"]

    lines = []

    lines.append("# ScoreSheet ML — Analysis Report")
    lines.append("")

    # ── 1. Dataset Summary ────────────────────────────────────────────────────
    lines.append("## 1. Dataset Overview")
    lines.append(f"- **Rows:** {rows}  |  **Features:** {cols}  |  **Size category:** {size}")
    lines.append(f"- **Target column:** `{target}`  |  **Classes:** {n_classes}")
    lines.append(f"- **Missing values:** {missing_ratio * 100:.1f}% of cells")
    lines.append(f"- **Task:** Classification (KDD pipeline)")
    lines.append("")

    # ── 2. Best Model Selection ───────────────────────────────────────────────
    lines.append("## 2. Best Model — Why Was It Selected?")
    lines.append(f"**Selected: {best_model}**")
    lines.append("")
    lines.append(
        f"Using 5-Fold Cross-Validation, `{best_model}` achieved the highest "
        f"**stability-adjusted F1 score** of **{best_stability:.4f}** "
        f"(Mean F1 = {best_f1:.4f}, Std = {best_std:.4f})."
    )
    lines.append("")
    lines.append(
        "The selection formula penalises models with high variance across folds: "
        "`score = mean_F1 − 0.5 × std`. This favors models with "
        "more consistent scores across the five folds."
    )
    lines.append("")

    # ── 3. Model Comparison ───────────────────────────────────────────────────
    lines.append("## 3. Model Comparison")
    lines.append("")
    lines.append("| Rank | Model | Mean F1 | Std Dev | Stability |")
    lines.append("|------|-------|---------|---------|-----------|")
    for i, (name, m) in enumerate(ranked, 1):
        f1  = m.get("mean", 0)
        std = m.get("std", 0)
        marker = " ★" if name == best_model else ""
        lines.append(f"| {i} | {name}{marker} | {f1:.4f} | {std:.4f} | {f1 - 0.5*std:.4f} |")
    lines.append("")

    # Brief per-model comment
    for name, m in ranked:
        f1  = m.get("mean", 0)
        std = m.get("std", 0)
        if name == "Logistic Regression":
            note = "Linear decision boundary; works best when classes are linearly separable."
        elif name == "KNN":
            note = "Instance-based; sensitive to feature scale (handled by StandardScaler in pipeline)."
        elif name == "Naive Bayes":
            note = "Fast, probabilistic; assumes feature independence — good baseline."
        elif name == "Decision Tree":
            note = "Interpretable; prone to overfitting without pruning."
        elif name == "Random Forest":
            note = "Ensemble of trees; robust to noise and high-dimensional data."
        else:
            note = ""
        lines.append(f"- **{name}** (F1 {f1:.4f}): {note}")
    lines.append("")

    # ── 4. Clustering Analysis ────────────────────────────────────────────────
    lines.append("## 4. Clustering Quality (Unsupervised View)")
    lines.append("")
    lines.append(
        f"Both K-Means and Hierarchical Clustering were applied to the same dataset "
        f"to understand its natural grouping structure."
    )
    lines.append("")
    lines.append(f"| Algorithm | Silhouette Score | Quality |")
    lines.append(f"|-----------|-----------------|---------|")
    lines.append(f"| K-Means | {k_score:.4f} | {_silhouette_label(k_score).capitalize()} |")
    lines.append(f"| Hierarchical | {h_score:.4f} | {_silhouette_label(h_score).capitalize()} |")
    lines.append("")
    if k_score == h_score:
        lines.append("Both methods have the same reported silhouette score.")
    else:
        lines.append(f"**{best_cluster}** produced the higher silhouette score.")
    if max(k_score, h_score) >= 0.5:
        lines.append("The score indicates **well-defined clusters** — the data has clear natural groupings.")
    elif max(k_score, h_score) >= 0.25:
        lines.append("The score indicates **moderate cluster separation** — some overlap exists between groups.")
    else:
        lines.append(
            "The low score suggests the data does not cluster cleanly in this feature space. "
            "Feature engineering or dimensionality reduction may help."
        )
    lines.append("")

    # ── 5. Recommendations ───────────────────────────────────────────────────
    lines.append("## 5. Recommendations")
    lines.append("")
    lines.append(f"1. **Hyperparameter tuning** for `{best_model}` — grid search over key parameters.")

    if missing_ratio > 0.05:
        lines.append("2. **Handle missing values** — consider domain-specific imputation beyond mean fill.")
    else:
        lines.append("2. **Feature engineering** — create interaction features or polynomial terms.")

    lines.append("3. **Evaluate once on an independent test set** for a final performance estimate.")
    lines.append("4. **Try boosting** (AdaBoost, Gradient Boosting) for potential accuracy gains beyond Random Forest.")
    lines.append("5. **Visualise decision boundaries** for KNN and Decision Tree to build intuition.")
    lines.append("")

    # ── 6. Next Steps ────────────────────────────────────────────────────────
    lines.append("## 6. Suggested Next Steps")
    lines.append("")
    lines.append(f"- Deploy `{best_model}` as a REST endpoint for real-time predictions.")
    lines.append("- Collect more labelled data if the dataset is small — model performance scales with data.")
    lines.append("- Explore dimensionality reduction (PCA) before clustering to improve silhouette scores.")
    lines.append("- Document the KDD lifecycle phases: data collection → preprocessing → modelling → evaluation → deployment.")
    lines.append("")
    lines.append("---")
    lines.append("*Report generated by the ScoreSheet ML pipeline.*")

    return "\n".join(lines)


# =============================================================================
# PUBLIC FUNCTION
# =============================================================================

def generate_agent_report(
    task: str,
    analysis: dict,
    supervised_results: dict | None,
    best_model: str | None,
    clustering_results: dict,
) -> str:
    """
    Use local reporting when Groq is unavailable.
    """
    if not GROQ_API_KEY:
        return _generate_fallback_report(analysis, supervised_results or {}, best_model or "", clustering_results)

    summary = {k: v for k, v in analysis.items() if k != "target_column"}
    prompt = f"""
You are an expert AI Data Scientist. Analyze the ML pipeline results and provide a structured report.

DATASET OVERVIEW:
{summary}

TASK: {task.upper()}

SUPERVISED LEARNING RESULTS:
{supervised_results}

BEST MODEL SELECTED: {best_model}

CLUSTERING RESULTS:
{clustering_results}

Your report must cover:
1. Why the selected model maximizes mean macro F1 minus 0.5 times its standard deviation across folds. Cite the measured values.
2. Comparison of all models trained — strengths and weaknesses
3. Clustering quality analysis (interpret silhouette scores: >0.5 good, 0.25-0.5 moderate, <0.25 poor)
4. Concrete recommendations for improving performance
5. Suggested next steps for deployment or further analysis

Use markdown formatting with numbered sections and bullet points.
"""

    try:
        report = _groq_report(prompt)
        if report:
            return report
    except (OSError, HTTPException, ValueError, KeyError, IndexError, TypeError, AttributeError):
        logger.warning("Groq request failed or returned an invalid report. Using local report.")

    return _generate_fallback_report(
        analysis=analysis,
        supervised_results=supervised_results or {},
        best_model=best_model or "",
        clustering_results=clustering_results,
    )
