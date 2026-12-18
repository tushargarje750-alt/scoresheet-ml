"""
models/registry.py — All classifiers used in the project.

Syllabus coverage:
  KNN               → Week 5
  Naive Bayes       → Week 6
  Decision Tree     → Week 7  (CART)
  Random Forest     → Week 8
  Logistic Regression → Week 12

Clustering (always runs alongside classification):
  K-Means           → Week 11
  Hierarchical      → Week 11
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from config import RANDOM_STATE

CLASSIFICATION_MODELS: dict = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN":                 KNeighborsClassifier(),
    "Naive Bayes":         GaussianNB(),
    "Decision Tree":       DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
}
