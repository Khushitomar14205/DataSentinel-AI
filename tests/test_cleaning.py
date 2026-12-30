"""Phase 5 cleaning-engine tests, including undo and original safety."""

import numpy as np
import pandas as pd

from core import cleaning_engine as ce


def _dirty():
    return pd.DataFrame({
        "id": [1, 2, 3, 3],
        "age": [30.0, np.nan, 40.0, 40.0],
        "city": ["Pune", " pune", "PUNE", "PUNE"],
        "signup_date": ["2024-01-05", "05/02/2024", "bad", "2024-03-01"],
    })


def test_impute_median_and_mode():
    df = _dirty()
    result = ce.impute_missing(df, "age", "median")
    assert result.affected == 1
    assert result.df["age"].isna().sum() == 0
    assert df["age"].isna().sum() == 1  # original untouched


def test_remove_duplicates_keep_first_and_last():
    df = _dirty()
    assert len(ce.remove_duplicates(df, ["id"], "first").df) == 3
    assert len(ce.remove_duplicates(df, ["id"], "last").df) == 3


def test_normalise_categories_and_strip():
    df = _dirty()
    result = ce.normalise_categories(df, "city")
    assert result.df["city"].nunique() == 1
    stripped = ce.strip_whitespace(df, "city")
    assert stripped.affected == 1


def test_outlier_cap_and_flag():
    df = pd.DataFrame({"x": [10.0] * 50 + [1000.0]})
    capped = ce.handle_outliers(df, "x", "cap")
    assert capped.df["x"].max() < 1000.0
    flagged = ce.handle_outliers(df, "x", "flag")
    assert flagged.df["x_outlier_flag"].sum() == 1
    assert flagged.df["x"].max() == 1000.0  # retained


def test_standardise_dates_counts_invalid():
    result = ce.standardise_dates(_dirty(), "signup_date")
    assert result.affected == 1  # "bad"
    assert result.df["signup_date"].iloc[0] == "2024-01-05"


def test_session_undo_and_history():
    df = _dirty()
    session = ce.CleaningSession(df)
    session.apply(ce.remove_duplicates(session.current, ["id"]))
    assert len(session.current) == 3
    session.apply(ce.impute_missing(session.current, "age", "median"))
    assert session.current["age"].isna().sum() == 0
    assert session.undo() is True
    assert session.current["age"].isna().sum() == 1
    assert session.undo() is True
    assert len(session.current) == 4
    assert session.undo() is False  # nothing left
    assert len(session.history) == 4  # 2 applies + 2 undos
    # Original never mutated through any of it.
    assert len(df) == 4 and df["age"].isna().sum() == 1


def test_drop_missing_and_column():
    df = _dirty()
    assert len(ce.drop_missing_rows(df, "age").df) == 3
    assert "city" not in ce.drop_column(df, "city").df.columns
