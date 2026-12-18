"""Generate reports from aggregate metrics with Groq or the local rules."""

import json
import logging
from http.client import HTTPException, HTTPSConnection

from config import CV_FOLDS, GROQ_API_KEY, GROQ_MODEL
from intelligence.model_selector import adjusted_score

logger = logging.getLogger(__name__)

MODEL_NOTES = {
    "Logistic Regression": "Linear decision boundary; works best when classes are linearly separable.",
    "KNN":                 "Instance-based; sensitive to feature scale, which the pipeline standardises.",
    "Naive Bayes":         "Fast and probabilistic; assumes features are independent.",
    "Decision Tree":       "Interpretable; prone to overfitting without pruning.",
    "Random Forest":       "Ensemble of trees; more stable than a single tree.",
}

# Anything that can contain a column name stays on this machine
PRIVATE_ANALYSIS_KEYS = {"target_column", "notes"}


# =============================================================================
# GROQ
# =============================================================================

def _groq_report(prompt: str) -> str:
    """Return the model's report, or "" if Groq did not produce a complete one."""
    request = {
        "model": GROQ_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_completion_tokens": 4000,
    }
    if "gpt-oss" in GROQ_MODEL:
        # Reasoning tokens count towards the limit above
        request["reasoning_effort"] = "low"

    connection = HTTPSConnection("api.groq.com", timeout=30)
    try:
        connection.request(
            "POST", "/openai/v1/chat/completions", body=json.dumps(request),
            headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
        )
        response = connection.getresponse()
        if response.status != 200:
            logger.warning("Groq returned HTTP %s for model %s. Using local report.", response.status, GROQ_MODEL)
            return ""
        choice = json.load(response)["choices"][0]
        if choice.get("finish_reason") != "stop":
            logger.warning("Groq stopped early (%s). Using local report.", choice.get("finish_reason"))
            return ""
        content = choice["message"]["content"]
        return content.strip() if isinstance(content, str) else ""
    finally:
        connection.close()


def _build_prompt(results: dict) -> str:
    summary = {k: v for k, v in results["analysis"].items() if k not in PRIVATE_ANALYSIS_KEYS}
    return f"""
You are an expert data scientist. Analyze these machine learning results and write a structured report.
Use only the numbers given here. Do not invent measurements.

DATASET OVERVIEW:
{json.dumps(summary)}

CLASSIFICATION RESULTS (macro F1 over {CV_FOLDS} stratified folds):
{json.dumps(results["supervised_results"])}

RANDOM-GUESS BASELINE: {json.dumps(results["baseline"])}

BEST MODEL SELECTED: {results["best_model"]}

CLUSTERING RESULTS:
{json.dumps(results["clustering_results"])}

Your report must cover:
1. Whether the best model clearly beats the random-guess baseline. If "beaten" is false, say plainly that no reliable link to the target was found and do not recommend deployment.
2. Why the selected model maximizes mean macro F1 minus 0.5 times its standard deviation across folds. Cite the measured values.
3. Comparison of all models trained: strengths and weaknesses
4. Clustering quality (silhouette above 0.5 good, 0.25-0.5 moderate, below 0.25 weak)
5. Concrete next steps

Use markdown formatting with numbered sections and bullet points.
"""


# =============================================================================
# LOCAL REPORT
# =============================================================================

def _silhouette_label(score: float) -> str:
    if score >= 0.5:
        return "good"
    if score >= 0.25:
        return "moderate"
    return "weak"


def _local_report(results: dict) -> str:
    """Build a structured report purely from the measured values."""
    analysis   = results["analysis"]
    models     = results["supervised_results"]
    best_model = results["best_model"]
    best       = models[best_model]
    baseline   = results["baseline"]
    clusters   = results["clustering_results"]
    k_score    = clusters["kmeans"]["silhouette_score"]
    h_score    = clusters["hierarchical"]["silhouette_score"]
    top_score  = max(k_score, h_score)

    lines = [
        "# ScoreSheet ML — Analysis Report",
        "",
        "## 1. Dataset",
        f"- **Rows:** {analysis['num_rows']}  |  **Features:** {analysis['num_cols']}  |  **Size category:** {analysis['size']}",
        f"- **Target column:** `{analysis['target_column']}`  |  **Classes:** {analysis['num_classes']}",
        f"- **Missing values:** {analysis['missing_ratio'] * 100:.1f}% of cells",
        *(f"- {note}" for note in analysis["notes"]),
        "",
        "## 2. Main Result",
    ]

    if baseline["beaten"]:
        lines.append(
            f"**{best_model}** has the best adjusted score, with a mean macro F1 of **{best['mean']:.4f}**. "
            f"Guessing labels at random scores {baseline['mean']:.4f}, so the features do help predict the target."
        )
    else:
        lines.append(
            f"**No model clearly beats guessing.** The best one, {best_model}, has a mean macro F1 of "
            f"**{best['mean']:.4f}** (std {best['std']:.4f}) against {baseline['mean']:.4f} for random guesses. "
            "These features do not show a reliable link to the target."
        )

    lines += [
        "",
        "## 3. Model Comparison",
        "",
        f"Scores come from {CV_FOLDS}-fold stratified cross-validation. Models are ranked by "
        "`mean F1 − 0.5 × std`, which favors consistent scores across folds.",
        "",
        "| Rank | Model | Mean F1 | Std Dev | Adjusted |",
        "|------|-------|---------|---------|----------|",
    ]
    for i, (name, m) in enumerate(models.items(), 1):
        lines.append(f"| {i} | {name} | {m['mean']:.4f} | {m['std']:.4f} | {adjusted_score(m):.4f} |")
    lines += [f"| – | Random guessing | {baseline['mean']:.4f} | – | – |", ""]
    lines += [f"- **{name}:** {MODEL_NOTES[name]}" for name in models]

    lines += [
        "",
        "## 4. Clustering",
        "",
        f"Both methods split the features into {clusters['n_clusters']} groups without seeing the target.",
        "",
        "| Algorithm | Silhouette Score | Separation |",
        "|-----------|------------------|------------|",
        f"| K-Means | {k_score:.4f} | {_silhouette_label(k_score).capitalize()} |",
        f"| Hierarchical | {h_score:.4f} | {_silhouette_label(h_score).capitalize()} |",
        "",
        "Both methods have the same silhouette score." if k_score == h_score
        else f"**{clusters['best']}** has the higher silhouette score, which shows {_silhouette_label(top_score)} separation.",
        "",
        "## 5. Next Steps",
        "",
    ]

    if baseline["beaten"]:
        steps = [
            f"**Tune {best_model}** with a grid search inside cross-validation.",
            "**Test once on data kept aside from the start** for a final performance estimate.",
            "**Try gradient boosting** as a further comparison.",
        ]
    else:
        steps = [
            "**Check the target and features.** Confirm the right target column was chosen.",
            "**Collect features with a plausible link to the target** before tuning any model.",
            "**Do not deploy a model from this dataset** at its current performance.",
        ]
    if analysis["missing_ratio"] > 0.05:
        steps.append("**Review the missing values.** Mean imputation can hide patterns in why they are missing.")
    if top_score < 0.5:
        steps.append("**Try other cluster counts.** Two groups may not match the structure of this data.")
    lines += [f"{i}. {step}" for i, step in enumerate(steps, 1)]

    return "\n".join(lines)


# =============================================================================
# PUBLIC FUNCTION
# =============================================================================

def generate_agent_report(results: dict) -> tuple[str, str]:
    """Return (report, source), where source is "groq" or "local"."""
    if GROQ_API_KEY:
        try:
            report = _groq_report(_build_prompt(results))
            if report:
                return report, "groq"
        except (OSError, HTTPException, ValueError, KeyError, IndexError, TypeError, AttributeError):
            logger.warning("Groq request failed or returned an invalid report. Using local report.")
    return _local_report(results), "local"
