"""Phase 4 anomaly-detection tests."""

import numpy as np
import pandas as pd
import pytest

from core.anomaly_detector import detect_anomalies
from ml.preprocessing import select_features


def _dataset(n=400):
    rng = np.random.default_rng(5)
    df = pd.DataFrame({
        "record_id": [f"R{i}" for i in range(n)],
        "age": rng.normal(40, 8, n),
        "income": rng.normal(60000, 10000, n),
        "segment": rng.choice(["A", "B", "C"], n),
        "constant": ["x"] * n,
    })
    # Plant obvious anomalies.
    df.loc[0, ["age", "income"]] = [119, 5_000_000]
    df.loc[1, ["age", "income"]] = [1, 100]
    return df


def test_feature_selection_excludes_id_and_constant():
    selection = select_features(_dataset())
    assert "age" in selection["numeric"]
    assert "segment" in selection["categorical"]
    assert "record_id" in selection["excluded"]
    assert "constant" in selection["excluded"]


def test_both_algorithms_flag_planted_anomalies():
    result = detect_anomalies(_dataset(), contamination=0.05)
    assert result["comparison"]["first_count"] > 0
    assert result["comparison"]["second_count"] > 0
    flagged_ids = set(result["isolation_flagged"]["record_id"])
    assert "R0" in flagged_ids
    assert 0 <= result["comparison"]["jaccard_overlap"] <= 1


def test_flagged_records_have_explanations():
    result = detect_anomalies(_dataset(), contamination=0.05)
    explanations = result["isolation_flagged"]["explanation"]
    assert explanations.str.len().min() > 10
    assert explanations.str.contains("robust SDs|rare|combination").any()


def test_no_usable_features_raises():
    df = pd.DataFrame({"only_id": [f"X{i}" for i in range(50)]})
    with pytest.raises(ValueError):
        detect_anomalies(df)
