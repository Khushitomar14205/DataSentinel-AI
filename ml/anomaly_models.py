"""Isolation Forest and Local Outlier Factor wrappers (Phase 4).

Both are unsupervised: they rank records by unusualness, they do not know
what a "correct" record is. `contamination` is the assumed fraction of
anomalies — it sets the flagging threshold, so it must be chosen honestly
and reported alongside results.

Scores are normalised so HIGHER = more anomalous for both models
(sklearn's raw decision_function is the opposite way round).
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor


def run_isolation_forest(matrix, contamination: float = 0.05,
                         n_estimators: int = 200,
                         random_state: int = 42) -> dict:
    """Isolation Forest: anomalies are isolated in fewer random splits,
    so their average path length across trees is shorter."""
    model = IsolationForest(
        contamination=contamination,
        n_estimators=n_estimators,
        random_state=random_state,
    )
    labels = model.fit_predict(matrix)  # -1 anomaly, 1 normal
    scores = -model.decision_function(matrix)  # flip: higher = stranger
    return {
        "algorithm": "Isolation Forest",
        "labels": labels,
        "scores": scores,
        "anomaly_mask": labels == -1,
        "params": {
            "contamination": contamination,
            "n_estimators": n_estimators,
            "random_state": random_state,
        },
    }


def run_lof(matrix, n_neighbors: int = 20,
            contamination: float = 0.05) -> dict:
    """Local Outlier Factor: a record is anomalous when its local density
    is much lower than its neighbours' density."""
    n_samples = matrix.shape[0]
    neighbours = max(2, min(n_neighbors, n_samples - 1))
    model = LocalOutlierFactor(
        n_neighbors=neighbours, contamination=contamination
    )
    labels = model.fit_predict(matrix)
    scores = -model.negative_outlier_factor_
    return {
        "algorithm": "Local Outlier Factor",
        "labels": labels,
        "scores": scores,
        "anomaly_mask": labels == -1,
        "params": {"n_neighbors": neighbours, "contamination": contamination},
    }


def compare_results(first: dict, second: dict) -> dict:
    """Agreement between two algorithms' flagged sets."""
    a, b = first["anomaly_mask"], second["anomaly_mask"]
    both = int(np.logical_and(a, b).sum())
    either = int(np.logical_or(a, b).sum())
    return {
        "first_count": int(a.sum()),
        "second_count": int(b.sum()),
        "both_flagged": both,
        "either_flagged": either,
        "jaccard_overlap": round(both / either, 3) if either else 1.0,
    }
