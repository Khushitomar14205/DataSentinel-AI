"""Profiling & Quality Assessment page (Phases 2-3).

Column explorer with real statistics and charts, the issue table with
severity filtering, expandable issue details, and rule-based recommendations
with approve/reject decisions stored in session state.
"""

import pandas as pd
import plotly.express as px
import streamlit as st

from core.quality_engine import SEVERITIES, issues_to_dataframe
from frontend.state import ensure_audit
from frontend.theme import kpi_card, style_figure
from utils.constants import COLOURS
from utils.validators import numeric_coercion, parse_dates

SEVERITY_COLOURS = {
    "Critical": COLOURS["critical"],
    "High": "#F97316",
    "Medium": COLOURS["warning"],
    "Low": COLOURS["secondary"],
}


def _column_explorer(df: pd.DataFrame, profile: dict) -> None:
    st.subheader("Column explorer")
    column = st.selectbox("Select a column", list(df.columns))
    prof = profile["column_profiles"][column]
    st.caption(
        f"Classified as **{prof['type']}** · dtype `{prof['dtype']}` · "
        f"{prof['unique']} unique values · {prof['missing']} missing "
        f"({prof['missing_pct']}%)"
    )
    left, right = st.columns([1, 1])
    with left:
        stats = {
            k: v for k, v in prof.items()
            if k not in ("column", "top_values") and not isinstance(v, dict)
        }
        st.dataframe(
            pd.DataFrame(
                {"Statistic": list(stats.keys()),
                 "Value": [str(v) for v in stats.values()]}
            ),
            width="stretch", hide_index=True,
        )
    with right:
        if prof["type"] == "numerical":
            values = numeric_coercion(df[column]).dropna()
            fig = px.histogram(
                values, nbins=40,
                color_discrete_sequence=[COLOURS["primary"]],
                labels={"value": column, "count": "Records"},
            )
            st.plotly_chart(style_figure(fig, f"Distribution of {column}"),
                            width="stretch")
            fig = px.box(
                values, orientation="h",
                color_discrete_sequence=[COLOURS["secondary"]],
            )
            st.plotly_chart(style_figure(fig, f"Box plot of {column}"),
                            width="stretch")
        elif prof["type"] == "datetime":
            parsed = parse_dates(df[column]).dropna()
            monthly = parsed.dt.to_period("M").value_counts().sort_index()
            fig = px.bar(
                x=[str(p) for p in monthly.index], y=monthly.values,
                labels={"x": "Month", "y": "Records"},
                color_discrete_sequence=[COLOURS["primary"]],
            )
            st.plotly_chart(style_figure(fig, f"{column} over time"),
                            width="stretch")
            if prof.get("invalid_dates"):
                st.warning(
                    f"{prof['invalid_dates']} values could not be parsed as dates."
                )
        else:
            top = prof.get("top_values", {})
            if top:
                fig = px.bar(
                    x=list(top.values()), y=list(top.keys()),
                    orientation="h",
                    labels={"x": "Records", "y": column},
                    color_discrete_sequence=[COLOURS["primary"]],
                )
                fig.update_layout(yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(
                    style_figure(fig, f"Top values in {column}"),
                    width="stretch",
                )


def _issues_section(audit: dict) -> None:
    st.subheader("Detected quality issues")
    issues = audit["issues"]
    if not issues:
        st.success("No quality issues detected by the rule engine. 🎉")
        return
    counts = audit["severity_counts"]
    cols = st.columns(4)
    for col, severity in zip(cols, SEVERITIES):
        with col:
            kpi_card(f"{severity} severity", str(counts[severity]), "issues")
    st.write("")
    selected = st.multiselect(
        "Filter by severity", SEVERITIES, default=SEVERITIES
    )
    filtered = [i for i in issues if i.severity in selected]
    st.dataframe(
        issues_to_dataframe(filtered)[
            ["Severity", "Issue", "Column", "Affected", "% affected"]
        ],
        width="stretch", hide_index=True,
    )
    for issue in filtered:
        title = (
            f"[{issue.severity}] {issue.name}"
            f"{f' — {issue.column}' if issue.column else ''} "
            f"({issue.affected_count} records, {issue.affected_pct}%)"
        )
        with st.expander(title):
            st.write(issue.description)
            st.write(f"**Suggested correction:** {issue.suggested_correction}")
            if issue.details:
                st.write(f"**Details:** {issue.details}")
            if issue.sample_records:
                st.write("**Sample affected records:**")
                st.dataframe(
                    pd.DataFrame(issue.sample_records),
                    width="stretch", hide_index=True,
                )


def _recommendations_section(audit: dict) -> None:
    st.subheader("Recommendations (rule-based)")
    st.caption(
        "Generated by transparent rules from the detected issues — not "
        "ML-generated insights. Approve or reject each one; approved items "
        "are your cleaning plan for the Cleaning Studio."
    )
    decisions = st.session_state.setdefault("recommendation_decisions", {})
    for idx, rec in enumerate(audit["recommendations"]):
        key = f"{rec.issue_name}|{rec.column}"
        title = (
            f"{rec.issue_name}{f' — {rec.column}' if rec.column else ''} "
            f"(confidence: {rec.confidence})"
        )
        with st.expander(title):
            st.write(f"**Problem:** {rec.problem}")
            st.write(f"**Why it matters:** {rec.why_it_matters}")
            st.write(f"**Recommended correction:** {rec.recommended_correction}")
            st.write(f"**Reason:** {rec.reason}")
            st.write(f"**Expected impact:** {rec.expected_impact}")
            st.write(f"**Risks:** {rec.risks}")
            current = decisions.get(key, "Undecided")
            choice = st.radio(
                "Your decision", ["Undecided", "Approved", "Rejected"],
                index=["Undecided", "Approved", "Rejected"].index(current),
                key=f"rec_decision_{idx}", horizontal=True,
            )
            decisions[key] = choice


def render() -> None:
    st.title("🔍 Profiling & Quality Assessment")
    df = st.session_state.get("df")
    if df is None:
        st.info("Load a dataset first (Upload Dataset page).")
        return
    audit = ensure_audit()
    profile = audit["profile"]
    st.caption(
        f"{st.session_state.get('dataset_name')} · {profile['rows']:,} rows × "
        f"{profile['columns']} columns · column types: "
        + ", ".join(f"{k} {v}" for k, v in profile["type_counts"].items())
    )
    _column_explorer(df, profile)
    st.divider()
    _issues_section(audit)
    st.divider()
    _recommendations_section(audit)
