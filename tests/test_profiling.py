"""Phase 2 profiling tests, including edge cases."""

import numpy as np
import pandas as pd

from core.data_profiler import classify_column, missing_mask, profile_dataset


def test_classification():
    df = pd.DataFrame({
        "user_id": [f"U{i}" for i in range(100)],
        "age": np.random.default_rng(0).integers(18, 80, 100),
        "city": ["Pune", "Delhi"] * 50,
        "is_active": [True, False] * 50,
        "signup_date": ["2024-01-05"] * 100,
        "email": [f"u{i}@x.com" for i in range(100)],
    })
    assert classify_column("user_id", df["user_id"]) == "identifier"
    assert classify_column("age", df["age"]) == "numerical"
    assert classify_column("city", df["city"]) == "categorical"
    assert classify_column("is_active", df["is_active"]) == "boolean"
    assert classify_column("signup_date", df["signup_date"]) == "datetime"
    # Email is text/categorical, never an identifier.
    assert classify_column("email", df["email"]) == "categorical"


def test_missing_tokens():
    series = pd.Series(["ok", "", "  ", "N/A", "NULL", "unknown", None, "fine"])
    assert missing_mask(series).sum() == 6


def test_numeric_profile_stats():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 100.0]})
    prof = profile_dataset(df)["column_profiles"]["x"]
    assert prof["type"] == "numerical"
    assert prof["median"] == 3.0
    assert prof["max"] == 100.0
    assert prof["iqr"] == 2.0


def test_entirely_missing_and_constant_columns():
    df = pd.DataFrame({
        "empty": [None] * 10,
        "constant": ["same"] * 10,
        "value": range(10),
    })
    profile = profile_dataset(df)
    assert profile["column_profiles"]["empty"]["missing_pct"] == 100.0
    assert profile["column_profiles"]["constant"]["unique"] == 1


def test_high_cardinality_categorical():
    df = pd.DataFrame({"notes": [f"note {i}" for i in range(200)]})
    prof = profile_dataset(df)["column_profiles"]["notes"]
    assert prof["unique"] == 200


def test_invalid_dates_counted():
    df = pd.DataFrame({"event_date": ["2024-01-01", "31-02-2024", "2024-03-01"] * 10})
    prof = profile_dataset(df)["column_profiles"]["event_date"]
    assert prof["type"] == "datetime"
    assert prof["invalid_dates"] == 10
