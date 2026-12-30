"""Rule-based data quality detection engine (Phase 2).

Every check produces structured Issue records. Rules are transparent and
documented — nothing here is a black box, and statistical outliers are
labelled as observations to verify, never automatically as errors.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from core.data_profiler import missing_mask, profile_dataset
from utils.validators import (
    email_validity,
    looks_like_date_column,
    looks_like_email_column,
    numeric_coercion,
    parse_dates,
)

SEVERITIES = ["Critical", "High", "Medium", "Low"]

# Known category synonyms mapped to a canonical spelling (normalised keys).
CATEGORY_SYNONYMS = {
    "bangalore": "bengaluru",
    "bombay": "mumbai",
    "madras": "chennai",
    "calcutta": "kolkata",
    "human resources": "hr",
    "eng": "engineering",
}

# Name-based plausible ranges: (name tokens, min allowed, max allowed, label).
# A value outside the range is "impossible" for that kind of field.
RANGE_RULES = [
    (("age",), 0, 120, "age must be between 0 and 120"),
    (("pct", "percent", "discount"), 0, 100, "a percentage must be 0-100"),
    (("rating",), 0, 5, "a rating is assumed to use a 0-5 scale"),
    (("experience",), 0, 60, "experience years must be 0-60"),
    (("year",), 1900, 2100, "a year must be 1900-2100"),
    (
        ("quantity", "qty", "count", "price", "salary", "income", "amount",
         "revenue", "cost", "stock"),
        0,
        None,
        "this field should not be negative",
    ),
]


@dataclass
class Issue:
    name: str
    category: str  # missing/duplicates/outliers/type/consistency/validity/schema
    column: str | None
    affected_count: int
    affected_pct: float
    severity: str
    description: str
    suggested_correction: str
    sample_records: list = field(default_factory=list)
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _severity(category: str, pct: float) -> str:
    """Severity from category weight + share of rows affected."""
    if category in ("missing", "validity", "duplicates"):
        if pct >= 20:
            return "Critical"
        if pct >= 5:
            return "High"
        if pct >= 1:
            return "Medium"
        return "Low"
    if category == "outliers":
        return "Medium" if pct >= 5 else "Low"
    if category == "consistency":
        return "High" if pct >= 10 else "Medium" if pct >= 2 else "Low"
    return "Medium" if pct >= 5 else "Low"


def _samples(df: pd.DataFrame, mask: pd.Series, limit: int = 5) -> list:
    rows = df[mask].head(limit)
    return [
        {str(k): (None if pd.isna(v) else str(v)) for k, v in row.items()}
        for row in rows.to_dict("records")
    ]


def _issue(df, name, category, column, mask, description, correction,
           details=None, severity=None) -> Issue:
    count = int(mask.sum())
    pct = round(100.0 * count / len(df), 2) if len(df) else 0.0
    return Issue(
        name=name,
        category=category,
        column=column,
        affected_count=count,
        affected_pct=pct,
        severity=severity or _severity(category, pct),
        description=description,
        suggested_correction=correction,
        sample_records=_samples(df, mask),
        details=details or {},
    )


# --------------------------------------------------------------------------
# Individual checks
# --------------------------------------------------------------------------

def check_missing(df: pd.DataFrame, profile: dict) -> list[Issue]:
    issues = []
    for name in df.columns:
        mask = missing_mask(df[name])
        if mask.sum() == 0:
            continue
        if mask.all():
            issues.append(_issue(
                df, "Entirely missing column", "missing", name, mask,
                f"Column '{name}' has no usable values at all.",
                "Drop the column or fix the upstream data source.",
                severity="Critical",
            ))
        else:
            issues.append(_issue(
                df, "Missing values", "missing", name, mask,
                f"Column '{name}' has {int(mask.sum())} missing values "
                f"({profile['column_profiles'][name]['missing_pct']}% of rows), "
                "including empty strings and tokens like N/A or NULL.",
                "Impute (median/mode) or drop rows, depending on why values "
                "are missing — see the recommendation for this issue.",
            ))
    return issues


def check_duplicates(df: pd.DataFrame, profile: dict) -> list[Issue]:
    issues = []
    dup_mask = df.duplicated(keep="first")
    if dup_mask.any():
        issues.append(_issue(
            df, "Duplicate rows", "duplicates", None, dup_mask,
            f"{int(dup_mask.sum())} rows are exact copies of an earlier row.",
            "Remove duplicate rows, keeping the first occurrence.",
        ))
    for name, prof in profile["column_profiles"].items():
        if prof["type"] != "identifier":
            continue
        series = df[name]
        dup_ids = series[series.notna() & series.duplicated(keep=False)]
        extra = series.notna() & series.duplicated(keep="first")
        if extra.any():
            issues.append(_issue(
                df, "Duplicate identifier values", "duplicates", name, extra,
                f"Identifier '{name}' repeats: {dup_ids.nunique()} values "
                f"appear more than once ({int(extra.sum())} extra rows). "
                "An ID should identify one record.",
                "Investigate whether these are duplicate records or an ID "
                "that is not actually unique; deduplicate or re-key.",
                details={"repeated_values": int(dup_ids.nunique())},
                severity="High" if extra.mean() < 0.05 else "Critical",
            ))
    return issues


def outlier_masks(values: pd.Series) -> dict[str, pd.Series]:
    """Three statistical outlier definitions over a numeric series.

    IQR: outside [Q1-1.5*IQR, Q3+1.5*IQR]. Z-score: |x-mean|/std > 3.
    Modified z-score: 0.6745*(x-median)/MAD > 3.5 (robust to the outliers
    themselves inflating the mean/std).
    """
    clean = values.dropna()
    masks = {k: pd.Series(False, index=values.index)
             for k in ("iqr", "zscore", "modified_zscore")}
    if len(clean) < 8:
        return masks
    q1, q3 = clean.quantile([0.25, 0.75])
    iqr = q3 - q1
    median = clean.median()
    if iqr > 0:
        masks["iqr"] = (values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)
    else:
        # Near-constant column: the fences collapse to a point, so anything
        # different from the median is unusual by construction.
        masks["iqr"] = values != median
    std = clean.std()
    if std and not np.isnan(std):
        masks["zscore"] = ((values - clean.mean()).abs() / std) > 3
    mad = (clean - median).abs().median()
    if mad > 0:
        masks["modified_zscore"] = (
            0.6745 * (values - median).abs() / mad
        ) > 3.5
    else:
        masks["modified_zscore"] = values != median
    return {k: m.fillna(False).astype(bool) for k, m in masks.items()}


def check_outliers(df: pd.DataFrame, profile: dict) -> list[Issue]:
    issues = []
    for name, prof in profile["column_profiles"].items():
        if prof["type"] != "numerical":
            continue
        values = numeric_coercion(df[name])
        masks = outlier_masks(values)
        mask = masks["iqr"]
        if not mask.any():
            continue
        issues.append(_issue(
            df, "Statistical outliers (IQR)", "outliers", name, mask,
            f"{int(mask.sum())} values in '{name}' lie outside the IQR fences "
            f"[{prof['q1'] - 1.5 * prof['iqr']:.4g}, "
            f"{prof['q3'] + 1.5 * prof['iqr']:.4g}]. Outliers are unusual "
            "observations, not automatically errors — verify before removing.",
            "Verify against the source; then cap (winsorize), flag, or keep "
            "with a documented reason.",
            details={
                "iqr_outliers": int(masks["iqr"].sum()),
                "zscore_outliers": int(masks["zscore"].sum()),
                "modified_zscore_outliers": int(masks["modified_zscore"].sum()),
            },
        ))
    return issues


def check_types(df: pd.DataFrame, profile: dict) -> list[Issue]:
    issues = []
    for name in df.columns:
        series = df[name]
        prof = profile["column_profiles"][name]
        non_null = series[~missing_mask(series)]
        if non_null.empty:
            continue
        # Numeric values stored as strings.
        if not pd.api.types.is_numeric_dtype(series) and prof["type"] == "numerical":
            mask = pd.Series(True, index=df.index) & ~missing_mask(series)
            issues.append(_issue(
                df, "Numeric values stored as text", "type", name, mask,
                f"Column '{name}' contains numbers but is stored as text, "
                "so arithmetic and sorting behave incorrectly.",
                "Convert the column to a numeric type.",
                severity="Medium",
            ))
        # Mixed Python types in one column (object dtype only).
        if series.dtype == object:
            types = non_null.map(type)
            if types.nunique() > 1:
                majority = types.value_counts().idxmax()
                mask = pd.Series(False, index=df.index)
                mask.loc[non_null.index] = types != majority
                if mask.any():
                    issues.append(_issue(
                        df, "Mixed data types", "type", name, mask,
                        f"Column '{name}' mixes types "
                        f"({', '.join(sorted(t.__name__ for t in types.unique()))}).",
                        "Standardise the column to one type.",
                    ))
        # Constant column.
        if non_null.nunique() == 1 and len(df) > 1:
            mask = pd.Series(True, index=df.index)
            issues.append(_issue(
                df, "Constant column", "schema", name, mask,
                f"Column '{name}' has the same value "
                f"('{non_null.iloc[0]}') in every row; it carries no information.",
                "Drop the column unless it is a deliberate flag.",
                severity="Low",
            ))
    return issues


def _normalise_category(value: str) -> str:
    key = re.sub(r"\s+", " ", str(value).strip().lower())
    return CATEGORY_SYNONYMS.get(key, key)


def category_variant_groups(series: pd.Series) -> dict[str, list[str]]:
    """Groups of raw spellings that mean the same category."""
    groups: dict[str, set[str]] = {}
    for value in series.dropna().astype(str).unique():
        groups.setdefault(_normalise_category(value), set()).add(value)
    return {k: sorted(v) for k, v in groups.items() if len(v) > 1}


def check_consistency(df: pd.DataFrame, profile: dict) -> list[Issue]:
    issues = []
    for name, prof in profile["column_profiles"].items():
        if prof["type"] not in ("categorical", "boolean"):
            continue
        series = df[name].astype("string")
        whitespace = series.str.strip().ne(series).fillna(False)
        if whitespace.any():
            issues.append(_issue(
                df, "Leading/trailing whitespace", "consistency", name,
                whitespace.astype(bool),
                f"{int(whitespace.sum())} values in '{name}' have leading or "
                "trailing spaces, so grouping treats them as different values.",
                "Strip whitespace from text values.",
            ))
        groups = category_variant_groups(df[name])
        if groups:
            variants = {v for vs in groups.values() for v in vs}
            # Rows whose spelling is not the most common spelling of its group.
            counts = df[name].astype(str).value_counts()
            canonical = {
                max(vs, key=lambda v: counts.get(v, 0)) for vs in groups.values()
            }
            non_canonical = variants - canonical
            mask = df[name].astype(str).isin(non_canonical)
            examples = "; ".join(
                f"{' / '.join(vs)}" for vs in list(groups.values())[:4]
            )
            issues.append(_issue(
                df, "Inconsistent category spellings", "consistency", name,
                mask,
                f"Column '{name}' spells the same category several ways: "
                f"{examples}. Counts and joins split across spellings.",
                "Normalise categories to one canonical spelling per group.",
                details={"variant_groups": groups},
            ))
    return issues


def check_validity(df: pd.DataFrame, profile: dict) -> list[Issue]:
    issues = []
    for name in df.columns:
        series = df[name]
        prof = profile["column_profiles"][name]
        present = ~missing_mask(series)

        if looks_like_email_column(name, series):
            invalid = present & ~email_validity(series)
            if invalid.any():
                issues.append(_issue(
                    df, "Invalid email addresses", "validity", name, invalid,
                    f"{int(invalid.sum())} values in '{name}' are not valid "
                    "email addresses (missing @ or domain).",
                    "Correct from source or set to missing; never guess an "
                    "email address.",
                ))

        if prof["type"] == "datetime" or looks_like_date_column(name):
            parsed = parse_dates(series)
            invalid = present & parsed.isna()
            if invalid.any():
                issues.append(_issue(
                    df, "Invalid dates", "validity", name, invalid,
                    f"{int(invalid.sum())} values in '{name}' cannot be parsed "
                    "as dates (e.g. 31-02-2024 does not exist).",
                    "Correct from source or set to missing, then standardise "
                    "to ISO format YYYY-MM-DD.",
                ))

        if prof["type"] == "numerical":
            values = numeric_coercion(series)
            lowered = name.lower()
            for tokens, low, high, label in RANGE_RULES:
                if not any(tok in lowered for tok in tokens):
                    continue
                mask = present & values.notna() & (values < low)
                if high is not None:
                    mask = mask | (present & values.notna() & (values > high))
                if mask.any():
                    issues.append(_issue(
                        df, "Impossible values", "validity", name, mask,
                        f"{int(mask.sum())} values in '{name}' are impossible: "
                        f"{label}. Range seen: {values.min():.4g} to "
                        f"{values.max():.4g}.",
                        "Verify against source; correct or set to missing. "
                        "Do not silently clip impossible values.",
                        details={"rule": label, "min_allowed": low,
                                 "max_allowed": high},
                    ))
                break  # one range rule per column, most specific first
    return issues


def detect_issues(df: pd.DataFrame, profile: dict | None = None) -> list[Issue]:
    """Run every check; issues sorted Critical -> Low, then by impact."""
    if profile is None:
        profile = profile_dataset(df)
    issues: list[Issue] = []
    issues += check_missing(df, profile)
    issues += check_duplicates(df, profile)
    issues += check_outliers(df, profile)
    issues += check_types(df, profile)
    issues += check_consistency(df, profile)
    issues += check_validity(df, profile)
    order = {sev: i for i, sev in enumerate(SEVERITIES)}
    issues.sort(key=lambda i: (order[i.severity], -i.affected_count))
    return issues


def issues_to_dataframe(issues: list[Issue]) -> pd.DataFrame:
    if not issues:
        return pd.DataFrame(columns=[
            "Issue", "Category", "Column", "Affected", "% affected",
            "Severity", "Description", "Suggested correction",
        ])
    return pd.DataFrame([
        {
            "Issue": i.name,
            "Category": i.category,
            "Column": i.column or "(whole dataset)",
            "Affected": i.affected_count,
            "% affected": i.affected_pct,
            "Severity": i.severity,
            "Description": i.description,
            "Suggested correction": i.suggested_correction,
        }
        for i in issues
    ])


def severity_counts(issues: list[Issue]) -> dict[str, int]:
    counts = {sev: 0 for sev in SEVERITIES}
    for issue in issues:
        counts[issue.severity] += 1
    return counts
