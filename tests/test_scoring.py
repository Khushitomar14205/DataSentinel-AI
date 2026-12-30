"""Phase 3 scoring + recommendation tests."""

import numpy as np
import pandas as pd

from core.audit import run_audit
from core.scoring_engine import classify


def test_classification_bands():
    assert classify(95) == "Excellent"
    assert classify(80) == "Good"
    assert classify(65) == "Fair"
    assert classify(45) == "Poor"
    assert classify(10) == "Critical"


def test_clean_dataset_scores_high():
    rng = np.random.default_rng(3)
    df = pd.DataFrame({
        "id": range(500),
        "value": rng.normal(50, 5, 500),
        "group": rng.choice(["A", "B", "C"], 500),
    })
    audit = run_audit(df)
    assert audit["score"]["overall"] >= 90
    assert set(audit["score"]["dimensions"]) == {
        "completeness", "uniqueness", "validity",
        "consistency", "schema_conformity",
    }


def test_dirty_dataset_scores_lower_and_recommends():
    clean = pd.DataFrame({
        "id": range(200),
        "income": np.random.default_rng(4).normal(50000, 5000, 200),
        "city": ["Pune"] * 200,
    })
    dirty = clean.copy()
    dirty.loc[:59, "income"] = np.nan
    dirty.loc[:99, "city"] = "pune "
    dirty = pd.concat([dirty, dirty.iloc[:20]], ignore_index=True)
    assert run_audit(dirty)["score"]["overall"] < run_audit(clean)["score"]["overall"]

    audit = run_audit(dirty)
    assert audit["recommendations"]
    for rec in audit["recommendations"]:
        assert rec.source == "Rule-based"
        assert rec.confidence in ("High", "Medium", "Low")
        assert rec.risks and rec.reason and rec.expected_impact


def test_weights_are_configurable_and_normalised():
    df = pd.DataFrame({"x": [1.0, None] * 50})
    audit = run_audit(df, weights={"completeness": 1.0, "uniqueness": 0.0,
                                   "validity": 0.0, "consistency": 0.0,
                                   "schema_conformity": 0.0})
    assert audit["score"]["overall"] == audit["score"]["dimensions"]["completeness"]
