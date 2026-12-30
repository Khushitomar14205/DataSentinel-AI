"""Data drift detection (Phase 6).

Compares a reference dataset with a current dataset:
- Numerical columns: Kolmogorov-Smirnov two-sample test (do the two samples
  plausibly come from the same distribution?) + Population Stability Index.
- Categorical columns: chi-square test on category proportions + PSI.
- Missing-value drift: change in missing % per column.
- Schema drift: added / removed / type-changed columns.

PSI interpretation (industry convention): <0.1 no significant shift,
0.1-0.25 moderate shift, >0.25 major shift.

This is DATA drift (input distributions changed). It is not concept drift
(the relationship between inputs and target changed), which cannot be
detected without labelled outcomes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from core.data_profiler import missing_mask, profile_dataset
from utils.validators import numeric_coercion

DEFAULT_THRESHOLDS = {
    "ks_pvalue": 0.05,      # below this, distributions differ significantly
    "chi2_pvalue": 0.05,
    "psi_moderate": 0.1,
    "psi_major": 0.25,
    "missing_drift_pct": 5.0,  # percentage-point change worth flagging
}


def population_stability_index(expected: np.ndarray,
                               actual: np.ndarray,
                               bins: int = 10) -> float:
    """PSI between two numeric samples using quantile bins from `expected`.

    PSI = sum over bins of (actual% - expected%) * ln(actual% / expected%).
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]
    if len(expected) < 10 or len(actual) < 10:
        return 0.0
    breakpoints = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(breakpoints) < 3:
        return 0.0
    breakpoints[0], breakpoints[-1] = -np.inf, np.inf
    exp_counts, _ = np.histogram(expected, bins=breakpoints)
    act_counts, _ = np.histogram(actual, bins=breakpoints)
    return _psi_from_counts(exp_counts, act_counts)


def _psi_from_counts(expected_counts, actual_counts) -> float:
    exp_pct = np.maximum(expected_counts / max(expected_counts.sum(), 1), 1e-4)
    act_pct = np.maximum(actual_counts / max(actual_counts.sum(), 1), 1e-4)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def categorical_psi(reference: pd.Series, current: pd.Series) -> float:
    categories = sorted(
        set(reference.dropna().astype(str)) | set(current.dropna().astype(str))
    )
    if len(categories) < 2:
        return 0.0
    ref_counts = reference.astype(str).value_counts()
    cur_counts = current.astype(str).value_counts()
    return _psi_from_counts(
        np.array([ref_counts.get(c, 0) for c in categories], dtype=float),
        np.array([cur_counts.get(c, 0) for c in categories], dtype=float),
    )


def _severity(psi: float, pvalue: float | None, thresholds: dict) -> str:
    if psi >= thresholds["psi_major"]:
        return "Major"
    if psi >= thresholds["psi_moderate"]:
        return "Moderate"
    if pvalue is not None and pvalue < 0.05:
        return "Minor"
    return "None"


def compare_datasets(reference: pd.DataFrame, current: pd.DataFrame,
                     thresholds: dict | None = None) -> dict:
    thresholds = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
    ref_profile = profile_dataset(reference)
    cur_profile = profile_dataset(current)

    ref_cols, cur_cols = set(reference.columns), set(current.columns)
    schema = {
        "added_columns": sorted(cur_cols - ref_cols),
        "removed_columns": sorted(ref_cols - cur_cols),
        "type_changes": [
            {
                "column": col,
                "reference_type": ref_profile["column_profiles"][col]["type"],
                "current_type": cur_profile["column_profiles"][col]["type"],
            }
            for col in sorted(ref_cols & cur_cols)
            if ref_profile["column_profiles"][col]["type"]
            != cur_profile["column_profiles"][col]["type"]
        ],
    }

    column_results = []
    for col in sorted(ref_cols & cur_cols):
        ref_type = ref_profile["column_profiles"][col]["type"]
        result = {"column": col, "type": ref_type}
        ref_missing = ref_profile["column_profiles"][col]["missing_pct"]
        cur_missing = cur_profile["column_profiles"][col]["missing_pct"]
        result["missing_pct_reference"] = ref_missing
        result["missing_pct_current"] = cur_missing
        result["missing_drift"] = bool(
            abs(cur_missing - ref_missing) >= thresholds["missing_drift_pct"]
        )

        if ref_type == "numerical":
            ref_values = numeric_coercion(reference[col]).dropna()
            cur_values = numeric_coercion(current[col]).dropna()
            if len(ref_values) >= 10 and len(cur_values) >= 10:
                ks = stats.ks_2samp(ref_values, cur_values)
                result["test"] = "Kolmogorov-Smirnov"
                result["statistic"] = round(float(ks.statistic), 4)
                result["p_value"] = float(ks.pvalue)
                result["psi"] = round(
                    population_stability_index(
                        ref_values.to_numpy(), cur_values.to_numpy()
                    ), 4)
                result["mean_reference"] = round(float(ref_values.mean()), 4)
                result["mean_current"] = round(float(cur_values.mean()), 4)
            else:
                result.update(test="Kolmogorov-Smirnov", statistic=None,
                              p_value=None, psi=0.0)
        elif ref_type in ("categorical", "boolean"):
            ref_counts = reference[col].dropna().astype(str).value_counts()
            cur_counts = current[col].dropna().astype(str).value_counts()
            categories = sorted(set(ref_counts.index) | set(cur_counts.index))
            result["test"] = "Chi-square"
            result["psi"] = round(
                categorical_psi(reference[col], current[col]), 4
            )
            if len(categories) >= 2 and len(reference) and len(current):
                table = np.array([
                    [ref_counts.get(c, 0) for c in categories],
                    [cur_counts.get(c, 0) for c in categories],
                ])
                # Chi-square needs expected counts; drop empty categories.
                table = table[:, table.sum(axis=0) > 0]
                if table.shape[1] >= 2:
                    chi2 = stats.chi2_contingency(table)
                    result["statistic"] = round(float(chi2.statistic), 4)
                    result["p_value"] = float(chi2.pvalue)
                else:
                    result["statistic"], result["p_value"] = None, None
            else:
                result["statistic"], result["p_value"] = None, None
            result["new_categories"] = sorted(
                set(cur_counts.index) - set(ref_counts.index)
            )
            result["disappeared_categories"] = sorted(
                set(ref_counts.index) - set(cur_counts.index)
            )
        else:
            result.update(test="Not tested (identifier/datetime)",
                          statistic=None, p_value=None, psi=0.0)

        result["drift_severity"] = _severity(
            result.get("psi", 0.0), result.get("p_value"), thresholds
        )
        result["drifted"] = result["drift_severity"] in ("Moderate", "Major") or (
            result.get("p_value") is not None
            and result["p_value"] < thresholds["ks_pvalue"]
            and result.get("psi", 0) >= thresholds["psi_moderate"]
        )
        column_results.append(result)

    drifted = [r["column"] for r in column_results if r["drifted"]]
    return {
        "reference_rows": int(len(reference)),
        "current_rows": int(len(current)),
        "schema": schema,
        "columns": column_results,
        "drifted_columns": drifted,
        "summary": (
            f"{len(drifted)} of {len(column_results)} shared columns show "
            "moderate or major drift (PSI >= "
            f"{thresholds['psi_moderate']}). Schema: "
            f"{len(schema['added_columns'])} added, "
            f"{len(schema['removed_columns'])} removed, "
            f"{len(schema['type_changes'])} type-changed columns. "
            "This measures data drift (input distributions), not concept "
            "drift, which needs labelled outcomes."
        ),
        "thresholds": thresholds,
    }


def drift_to_dataframe(drift: dict) -> pd.DataFrame:
    rows = []
    for r in drift["columns"]:
        rows.append({
            "Column": r["column"],
            "Type": r["type"],
            "Test": r.get("test"),
            "Statistic": r.get("statistic"),
            "p-value": (round(r["p_value"], 4)
                        if r.get("p_value") is not None else None),
            "PSI": r.get("psi"),
            "Severity": r["drift_severity"],
            "Drifted": r["drifted"],
            "Missing % (ref)": r["missing_pct_reference"],
            "Missing % (current)": r["missing_pct_current"],
        })
    return pd.DataFrame(rows)
