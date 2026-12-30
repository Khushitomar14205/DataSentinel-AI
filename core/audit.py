"""Audit orchestration: profile + issues + score + recommendations.

One entry point so the UI, reports and tests all run the identical pipeline.
"""

from __future__ import annotations

import pandas as pd

from core.data_profiler import profile_dataset
from core.quality_engine import detect_issues, severity_counts
from core.recommendation_engine import generate_recommendations
from core.scoring_engine import score_dataset


def run_audit(df: pd.DataFrame, weights: dict | None = None) -> dict:
    profile = profile_dataset(df)
    issues = detect_issues(df, profile)
    score = score_dataset(df, profile, issues, weights)
    recommendations = generate_recommendations(issues, profile)
    return {
        "profile": profile,
        "issues": issues,
        "score": score,
        "recommendations": recommendations,
        "severity_counts": severity_counts(issues),
        "insights": automated_insights(df, profile, issues, score),
    }


def automated_insights(df, profile, issues, score) -> list[str]:
    """Plain-language findings generated from the actual audit results."""
    insights = [
        f"Overall data quality score is {score['overall']}/100 "
        f"({score['classification']})."
    ]
    if not issues:
        insights.append("No quality issues detected by the rule engine.")
        return insights
    counts = severity_counts(issues)
    insights.append(
        f"{len(issues)} issues found: {counts['Critical']} critical, "
        f"{counts['High']} high, {counts['Medium']} medium, "
        f"{counts['Low']} low severity."
    )
    for issue in issues[:5]:
        where = f" in '{issue.column}'" if issue.column else ""
        insights.append(
            f"{issue.name}{where}: {issue.affected_count} records "
            f"({issue.affected_pct}% of rows) — {issue.severity} severity."
        )
    worst_column = min(score["column_scores"], key=score["column_scores"].get)
    insights.append(
        f"Lowest-quality column is '{worst_column}' "
        f"({score['column_scores'][worst_column]}/100); clean it first for "
        "the fastest score improvement."
    )
    return insights
