"""Configurable 0-100 data quality scoring engine (Phase 3).

Five dimensions, each 0-100, combined with configurable weights:

- Completeness (30%): 100 * (1 - missing cells / total cells), where missing
  includes empty strings and tokens like N/A or NULL.
- Uniqueness (20%): average of row uniqueness (1 - duplicate rows / rows)
  and identifier uniqueness (1 - extra duplicate ID rows / rows); row
  uniqueness alone when there is no identifier column.
- Validity (25%): 100 minus the summed "% of rows affected" of validity
  issues (invalid emails/dates, impossible values), taking only the largest
  issue per column so overlapping checks do not double-count. Capped at 0.
- Consistency (15%): same deduction method over consistency issues
  (whitespace, category spelling variants).
- Schema conformity (10%): 100 minus 10 points per schema/type issue
  (constant column, numeric-as-text, mixed types).

Honest limit: this scores internal quality only. Without trusted reference
data, no tool can verify that values are *accurate* — a clean-looking
dataset can still be wrong.
"""

from __future__ import annotations

import pandas as pd

from core.quality_engine import Issue

DEFAULT_WEIGHTS = {
    "completeness": 0.30,
    "uniqueness": 0.20,
    "validity": 0.25,
    "consistency": 0.15,
    "schema_conformity": 0.10,
}

BANDS = [
    (90, "Excellent"),
    (75, "Good"),
    (60, "Fair"),
    (40, "Poor"),
    (0, "Critical"),
]


def classify(score: float) -> str:
    for threshold, label in BANDS:
        if score >= threshold:
            return label
    return "Critical"


def _deduction(issues: list[Issue], category: str) -> float:
    """Largest affected-% per column, summed — avoids double-counting
    overlapping checks on the same column."""
    per_column: dict[str, float] = {}
    for issue in issues:
        if issue.category != category:
            continue
        key = issue.column or "(dataset)"
        per_column[key] = max(per_column.get(key, 0.0), issue.affected_pct)
    return min(100.0, sum(per_column.values()))


def score_dataset(
    df: pd.DataFrame,
    profile: dict,
    issues: list[Issue],
    weights: dict | None = None,
) -> dict:
    weights = dict(weights or DEFAULT_WEIGHTS)
    total_weight = sum(weights.values())
    weights = {k: v / total_weight for k, v in weights.items()}
    rows = max(len(df), 1)
    total_cells = max(rows * max(df.shape[1], 1), 1)

    completeness = 100.0 * (1 - profile["missing_cells"] / total_cells)

    row_uniqueness = 100.0 * (1 - profile["duplicate_rows"] / rows)
    id_issues = [i for i in issues if i.name == "Duplicate identifier values"]
    if id_issues:
        worst_id = max(i.affected_count for i in id_issues)
        id_uniqueness = 100.0 * (1 - worst_id / rows)
        uniqueness = (row_uniqueness + id_uniqueness) / 2
    else:
        uniqueness = row_uniqueness

    validity = max(0.0, 100.0 - _deduction(issues, "validity"))
    consistency = max(0.0, 100.0 - _deduction(issues, "consistency"))
    schema_issues = [i for i in issues if i.category in ("schema", "type")]
    schema = max(0.0, 100.0 - 10.0 * len(schema_issues))

    dimensions = {
        "completeness": round(completeness, 1),
        "uniqueness": round(uniqueness, 1),
        "validity": round(validity, 1),
        "consistency": round(consistency, 1),
        "schema_conformity": round(schema, 1),
    }
    overall = round(
        sum(dimensions[k] * weights[k] for k in dimensions), 1
    )
    return {
        "overall": overall,
        "classification": classify(overall),
        "dimensions": dimensions,
        "weights": {k: round(v, 3) for k, v in weights.items()},
        "column_scores": column_scores(df, profile, issues),
        "methodology": (
            "Weighted average of completeness (30%), uniqueness (20%), "
            "validity (25%), consistency (15%) and schema conformity (10%). "
            "Internal quality only — accuracy cannot be verified without "
            "trusted reference data."
        ),
    }


def column_scores(df: pd.DataFrame, profile: dict,
                  issues: list[Issue]) -> dict[str, float]:
    """Per-column 0-100: start at 100, deduct the column's missing % and
    the largest validity/consistency affected-% touching it."""
    scores = {}
    for name, prof in profile["column_profiles"].items():
        deduction = prof["missing_pct"]
        for category in ("validity", "consistency", "duplicates"):
            pcts = [i.affected_pct for i in issues
                    if i.column == name and i.category == category]
            if pcts:
                deduction += max(pcts)
        scores[name] = round(max(0.0, 100.0 - deduction), 1)
    return scores
