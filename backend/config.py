"""
config.py — Central configuration for ScoreSheet ML.
All constants, thresholds, and environment variables live here.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── Groq LLM ────────────────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "").strip() or "openai/gpt-oss-120b"

# ── API ───────────────────────────────────────────────────────────────────────
# Comma-separated origins to allow besides localhost, e.g. a deployed frontend
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]
MAX_UPLOAD_BYTES = 10 * 1024 * 1024

# ── Cross-validation ──────────────────────────────────────────────────────────
CV_FOLDS = 5
RANDOM_STATE = 42
BASELINE_REPEATS = 20      # random-guess runs averaged into the baseline score

# ── Target preparation ────────────────────────────────────────────────────────
# A numeric target with more unique values than this is grouped into classes
MAX_CLASSIFICATION_UNIQUE = 20

# ── Dataset size labels ───────────────────────────────────────────────────────
SIZE_SMALL_THRESHOLD  = 1_000
SIZE_MEDIUM_THRESHOLD = 10_000

# ── Model selection ───────────────────────────────────────────────────────────
KNN_MAX_ROWS = 10_000      # KNN compares every row to every other row

# ── Categorical features ──────────────────────────────────────────────────────
MAX_CATEGORIES = 20        # rarer categories share one "infrequent" column

# ── Clustering ────────────────────────────────────────────────────────────────
DEFAULT_N_CLUSTERS = 2
CLUSTERING_MAX_ROWS = 5_000  # hierarchical clustering memory grows with rows²
