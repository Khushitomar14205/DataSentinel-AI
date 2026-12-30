"""Phase 6 drift-detection tests."""

import numpy as np
import pandas as pd

from core.drift_detector import compare_datasets, population_stability_index


def _frame(mean, seed, n=500):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "income": rng.normal(mean, 10000, n),
        "segment": rng.choice(["A", "B"], n, p=[0.7, 0.3]),
    })


def test_psi_zero_for_identical_and_large_for_shifted():
    rng = np.random.default_rng(6)
    base = rng.normal(0, 1, 1000)
    assert population_stability_index(base, base.copy()) < 0.01
    assert population_stability_index(base, base + 2) > 0.25


def test_no_drift_for_same_distribution():
    drift = compare_datasets(_frame(60000, 7), _frame(60000, 8))
    assert drift["drifted_columns"] == []


def test_major_drift_detected_on_shift():
    drift = compare_datasets(_frame(60000, 9), _frame(120000, 10))
    assert "income" in drift["drifted_columns"]
    income = next(r for r in drift["columns"] if r["column"] == "income")
    assert income["psi"] >= 0.25
    assert income["p_value"] < 0.05


def test_schema_and_missing_drift():
    reference = _frame(60000, 11)
    current = _frame(60000, 12).drop(columns=["segment"])
    current["new_col"] = 1
    current.loc[:99, "income"] = np.nan
    drift = compare_datasets(reference, current)
    assert drift["schema"]["added_columns"] == ["new_col"]
    assert drift["schema"]["removed_columns"] == ["segment"]
    income = next(r for r in drift["columns"] if r["column"] == "income")
    assert income["missing_drift"] is True
