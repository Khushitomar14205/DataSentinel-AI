"""Automated data profiling engine (Phase 2).

Classifies every column and computes descriptive statistics. Pure pandas —
no Streamlit — so it can be unit-tested and reused by reports.

Column classification heuristics (checked in this order):
1. boolean      — bool dtype, or <=2 distinct values from {true/false/yes/no/y/n}
2. datetime     — datetime dtype, or a date-like name with >=50% parseable
                  values, or >=90% of values parse as dates
3. identifier   — name looks like an ID (id/code/key/uuid tokens)
4. numerical    — numeric dtype, or >=90% of non-null values parse as numbers
                  (the quality engine separately flags numeric-as-string)
5. identifier   — >=98% unique string values that are not email/name-like
6. categorical  — everything else (including email/name text columns)
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

from utils.constants import MISSING_TOKENS
from utils.validators import looks_like_date_column, numeric_coercion, parse_dates

BOOLEAN_TOKENS = {"true", "false", "yes", "no", "y", "n"}
ID_NAME_PATTERN = re.compile(r"(^id$|_id$|^id_|_code$|_key$|uuid|guid)", re.I)
TEXT_NAME_TOKENS = ("email", "name", "address", "description", "comment")


def missing_mask(series: pd.Series) -> pd.Series:
    """True where a value is missing: NaN/None, empty or whitespace-only
    string, or a missing token such as 'N/A', 'NULL', 'UNKNOWN'."""
    mask = series.isna()
    if pd.api.types.is_string_dtype(series) or series.dtype == object:
        text = series.astype("string").str.strip().str.lower()
        mask = mask | text.isin(MISSING_TOKENS).fillna(False)
    return mask.astype(bool)


def classify_column(name: str, series: pd.Series) -> str:
    non_null = series[~missing_mask(series)]
    if non_null.empty:
        return "categorical"
    lowered_name = name.lower()

    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    unique_text = {str(v).strip().lower() for v in non_null.unique()}
    if len(unique_text) <= 2 and unique_text <= BOOLEAN_TOKENS:
        return "boolean"

    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if not pd.api.types.is_numeric_dtype(series):
        parsed = parse_dates(non_null)
        parse_rate = float(parsed.notna().mean())
        # A date-named column that mostly parses is a datetime column with
        # some invalid dates — exactly what the quality engine must flag.
        if looks_like_date_column(name) and parse_rate >= 0.5:
            return "datetime"
        if parse_rate >= 0.9 and _looks_date_shaped(non_null):
            return "datetime"

    if ID_NAME_PATTERN.search(name):
        return "identifier"

    if pd.api.types.is_numeric_dtype(series):
        return "numerical"
    numeric_rate = float(numeric_coercion(non_null).notna().mean())
    if numeric_rate >= 0.9:
        return "numerical"

    uniqueness = non_null.nunique() / len(non_null)
    if (
        uniqueness >= 0.98
        and not any(tok in lowered_name for tok in TEXT_NAME_TOKENS)
    ):
        return "identifier"
    return "categorical"


def _looks_date_shaped(series: pd.Series) -> bool:
    sample = series.astype(str).head(50)
    return bool(sample.str.contains(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{2,4}").mean() > 0.5)


def _clean_float(value) -> float | None:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return float(value)


def profile_column(name: str, series: pd.Series) -> dict:
    kind = classify_column(name, series)
    total = len(series)
    missing = int(missing_mask(series).sum())
    profile: dict = {
        "column": name,
        "type": kind,
        "dtype": str(series.dtype),
        "count": total,
        "missing": missing,
        "missing_pct": round(100.0 * missing / total, 2) if total else 0.0,
        "unique": int(series.nunique(dropna=True)),
    }
    non_null = series[~missing_mask(series)]

    if kind == "numerical":
        values = numeric_coercion(non_null).dropna()
        if not values.empty:
            q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
            mode = values.mode()
            profile.update(
                mean=_clean_float(values.mean()),
                median=_clean_float(median),
                mode=_clean_float(mode.iloc[0]) if not mode.empty else None,
                std=_clean_float(values.std()),
                variance=_clean_float(values.var()),
                min=_clean_float(values.min()),
                max=_clean_float(values.max()),
                q1=_clean_float(q1),
                q3=_clean_float(q3),
                iqr=_clean_float(q3 - q1),
                skewness=_clean_float(values.skew()) if len(values) > 2 else None,
                kurtosis=_clean_float(values.kurt()) if len(values) > 3 else None,
            )
    elif kind == "datetime":
        parsed = parse_dates(non_null)
        valid = parsed.dropna()
        profile["invalid_dates"] = int(parsed.isna().sum())
        if not valid.empty:
            profile["min_date"] = str(valid.min().date())
            profile["max_date"] = str(valid.max().date())
            profile["date_range_days"] = int((valid.max() - valid.min()).days)
            # Largest gap between consecutive distinct dates.
            distinct = pd.Series(valid.dt.normalize().unique()).sort_values()
            gaps = distinct.diff().dt.days
            profile["largest_gap_days"] = (
                int(gaps.max()) if gaps.notna().any() else 0
            )
    else:  # categorical / boolean / identifier
        counts = non_null.astype(str).value_counts()
        profile["cardinality"] = int(counts.size)
        if not counts.empty:
            profile["most_frequent"] = str(counts.index[0])
            profile["most_frequent_count"] = int(counts.iloc[0])
            profile["least_frequent"] = str(counts.index[-1])
            profile["least_frequent_count"] = int(counts.iloc[-1])
            rare = counts[counts / max(total, 1) < 0.01]
            profile["rare_categories"] = int(rare.size)
            profile["top_values"] = {
                str(k): int(v) for k, v in counts.head(10).items()
            }
    return profile


def profile_dataset(df: pd.DataFrame) -> dict:
    """Full profile: dataset summary + per-column profiles."""
    columns = {name: profile_column(name, df[name]) for name in df.columns}
    type_counts: dict[str, int] = {}
    for prof in columns.values():
        type_counts[prof["type"]] = type_counts.get(prof["type"], 0) + 1
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "column_profiles": columns,
        "type_counts": type_counts,
        "missing_cells": int(sum(p["missing"] for p in columns.values())),
        "duplicate_rows": int(df.duplicated().sum()),
    }


def correlation_matrix(df: pd.DataFrame, profile: dict | None = None) -> pd.DataFrame:
    """Pearson correlations between numerical columns (empty if <2)."""
    if profile is None:
        profile = profile_dataset(df)
    numeric_cols = [
        name
        for name, prof in profile["column_profiles"].items()
        if prof["type"] == "numerical"
    ]
    if len(numeric_cols) < 2:
        return pd.DataFrame()
    numeric = df[numeric_cols].apply(numeric_coercion)
    return numeric.corr(numeric_only=True)
