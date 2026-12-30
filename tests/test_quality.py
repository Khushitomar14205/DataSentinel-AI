"""Phase 2 quality-engine tests."""

import numpy as np
import pandas as pd

from core.quality_engine import detect_issues, outlier_masks


def _names(issues):
    return {(i.name, i.column) for i in issues}


def test_detects_planted_issue_kinds():
    rng = np.random.default_rng(1)
    n = 200
    df = pd.DataFrame({
        "customer_id": [f"C{i}" for i in range(n)],
        "email": [f"u{i}@x.com" for i in range(n)],
        "age": rng.integers(20, 60, n).astype(float),
        "city": rng.choice(["Pune", "pune", "PUNE ", "Delhi"], n),
        "discount_pct": rng.uniform(0, 40, n),
    })
    df.loc[0:4, "customer_id"] = "C0"          # duplicate IDs
    df.loc[0:3, "email"] = "not-an-email"      # invalid emails
    df.loc[0:2, "age"] = -5                    # impossible ages
    df.loc[0:2, "discount_pct"] = 150          # impossible percentages
    df.loc[5:14, "age"] = np.nan               # missing
    df = pd.concat([df, df.iloc[:5]], ignore_index=True)  # duplicate rows

    found = _names(detect_issues(df))
    assert ("Duplicate identifier values", "customer_id") in found
    assert ("Invalid email addresses", "email") in found
    assert ("Impossible values", "age") in found
    assert ("Impossible values", "discount_pct") in found
    assert ("Missing values", "age") in found
    assert ("Duplicate rows", None) in found
    assert ("Inconsistent category spellings", "city") in found


def test_clean_data_has_no_high_severity_issues():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({
        "id": range(500),
        "value": rng.normal(100, 10, 500),
        "group": rng.choice(["A", "B"], 500),
    })
    issues = detect_issues(df)
    assert all(i.severity in ("Low", "Medium") for i in issues)


def test_outlier_masks_agree_on_extreme_value():
    values = pd.Series([10.0] * 50 + [11.0, 9.0, 1000.0])
    masks = outlier_masks(values)
    assert masks["iqr"].iloc[-1]
    assert masks["modified_zscore"].iloc[-1]


def test_mixed_types_and_numeric_as_text():
    df = pd.DataFrame({
        "amount": [str(i) for i in range(100)],          # numeric as text
        "mixed": [1, "two", 3, "four"] * 25,             # mixed types
    })
    found = _names(detect_issues(df))
    assert ("Numeric values stored as text", "amount") in found
    assert ("Mixed data types", "mixed") in found


def test_issue_records_are_structured():
    df = pd.DataFrame({"x": [1.0, None, None] * 20})
    issues = detect_issues(df)
    assert issues
    for issue in issues:
        assert issue.severity in ("Critical", "High", "Medium", "Low")
        assert issue.affected_count > 0
        assert issue.suggested_correction
