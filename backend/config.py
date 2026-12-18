"""
config.py — Central configuration for the ScoreSheet ML.
All constants, thresholds, and environment variables live here.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── Groq LLM ────────────────────────────────────────────────────────────────
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# ── Cross-validation ──────────────────────────────────────────────────────────
CV_FOLDS = 5

# ── Task detection thresholds ─────────────────────────────────────────────────
# Target with <= MAX_CLASSIFICATION_UNIQUE unique values → classification
MAX_CLASSIFICATION_UNIQUE = 20
# OR target unique-value ratio < this fraction → classification
MAX_CLASSIFICATION_RATIO  = 0.05

# ── Dataset size labels ───────────────────────────────────────────────────────
SIZE_SMALL_THRESHOLD  = 1_000
SIZE_MEDIUM_THRESHOLD = 10_000

# ── Model recommendation thresholds ──────────────────────────────────────────
HIGH_DIMENSION_THRESHOLD = 20      # cols > this → add tree/forest models
HIGH_MISSING_THRESHOLD   = 0.10   # missing ratio > this → add Random Forest

# ── Clustering ────────────────────────────────────────────────────────────────
DEFAULT_N_CLUSTERS = 2
