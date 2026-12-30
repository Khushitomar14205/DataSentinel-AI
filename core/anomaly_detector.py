"""ML anomaly detection orchestration (Phase 4).

Prepares features, runs Isolation Forest and LOF, attaches explanations to
flagged records and compares the two algorithms.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ml.anomaly_models import compare_results, run_isolation_forest, run_lof
from ml.explainability import explain_flagged
from ml.preprocessing import prepare_features


def detect_anomalies(
    df: pd.DataFrame,
    profile: dict | None = None,
    contamination: float = 0.05,
    n_estimators: int = 200,
    n_neighbors: int = 20,
    random_state: int = 42,
) -> dict:
    matrix, feature_names, selection = prepare_features(df, profile)
    isolation = run_isolation_forest(
        matrix, contamination, n_estimators, random_state
    )
    lof = run_lof(matrix, n_neighbors, contamination)
    comparison = compare_results(isolation, lof)

    def flagged_frame(result: dict) -> pd.DataFrame:
        mask = result["anomaly_mask"]
        frame = df.loc[mask].copy()
        frame.insert(0, "anomaly_score",
                     np.round(result["scores"][mask], 4))
        frame["explanation"] = explain_flagged(
            df, mask, selection["numeric"], selection["categorical"]
        )
        return frame.sort_values("anomaly_score", ascending=False)

    return {
        "isolation_forest": isolation,
        "lof": lof,
        "comparison": comparison,
        "feature_names": feature_names,
        "selection": selection,
        "isolation_flagged": flagged_frame(isolation),
        "lof_flagged": flagged_frame(lof),
        "total_records": int(len(df)),
        "contamination": contamination,
    }
