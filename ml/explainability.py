"""Honest explanations for flagged records (Phase 4).

Unsupervised models have no ground truth, so SHAP-style attributions would
imply a precision that does not exist. Instead each flagged record is
explained by feature deviation: how many robust standard deviations
(MAD-based) each numeric value sits from its column median, and whether a
categorical value is rare. That answers "what is unusual about this row?"
without pretending to know why the model flagged it.
"""

from __future__ import annotations

import pandas as pd

from utils.validators import numeric_coercion


def _robust_z(value: float, median: float, mad: float) -> float:
    if mad == 0 or pd.isna(value):
        return 0.0
    return float(0.6745 * (value - median) / mad)


def explain_record(df: pd.DataFrame, row_index, numeric_cols: list[str],
                   categorical_cols: list[str], top_n: int = 3) -> str:
    row = df.loc[row_index]
    deviations = []
    for col in numeric_cols:
        values = numeric_coercion(df[col]).dropna()
        if values.empty:
            continue
        median = values.median()
        mad = (values - median).abs().median()
        value = numeric_coercion(pd.Series([row[col]])).iloc[0]
        z = _robust_z(value, median, mad)
        if abs(z) >= 2:
            deviations.append((
                abs(z),
                f"{col}={value:.4g} is {abs(z):.1f} robust SDs "
                f"{'above' if z > 0 else 'below'} the median ({median:.4g})",
            ))
    for col in categorical_cols:
        value = row[col]
        if pd.isna(value):
            deviations.append((2.0, f"{col} is missing"))
            continue
        frequency = float((df[col].astype(str) == str(value)).mean())
        if frequency < 0.02:
            deviations.append((
                2.5,
                f"{col}='{value}' is rare ({frequency * 100:.1f}% of records)",
            ))
    if not deviations:
        return (
            "No single feature is extreme; the record is unusual through a "
            "combination of values rather than one outlier field."
        )
    deviations.sort(reverse=True)
    return "; ".join(text for _, text in deviations[:top_n]) + "."


def explain_flagged(df: pd.DataFrame, mask, numeric_cols: list[str],
                    categorical_cols: list[str]) -> list[str]:
    flagged_index = df.index[mask]
    return [
        explain_record(df, idx, numeric_cols, categorical_cols)
        for idx in flagged_index
    ]
