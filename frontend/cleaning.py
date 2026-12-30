"""Data Cleaning Studio page (Phase 5).

Confirm-before-apply workflow: choose an operation, preview affected
records and before/after statistics, then apply. Undo stack, history log,
quality score before vs after, and downloads. The original dataset is
never overwritten.
"""

import io

import pandas as pd
import streamlit as st

from core import cleaning_engine as ce
from core.audit import run_audit
from frontend.state import ensure_audit, get_cleaning_session, log_history
from frontend.theme import kpi_card

OPERATIONS = [
    "Impute missing values",
    "Drop rows with missing values",
    "Drop column",
    "Remove duplicate rows",
    "Handle outliers",
    "Strip whitespace",
    "Standardise capitalisation",
    "Normalise categories",
    "Standardise dates",
    "Convert column type",
]


def _preview(session, result) -> None:
    st.write(f"**Preview:** {result.description}")
    before, after = session.current, result.df
    st.dataframe(
        pd.DataFrame({
            "Metric": ["Rows", "Columns", "Missing cells", "Duplicate rows"],
            "Before": [len(before), before.shape[1],
                       int(before.isna().sum().sum()),
                       int(before.duplicated().sum())],
            "After": [len(after), after.shape[1],
                      int(after.isna().sum().sum()),
                      int(after.duplicated().sum())],
        }),
        width="stretch", hide_index=True,
    )
    if st.button("✅ Confirm and apply", type="primary"):
        session.apply(result)
        log_history(f"Cleaning: {result.description}")
        st.success(result.description)
        st.rerun()


def render() -> None:
    st.title("🧹 Data Cleaning Studio")
    df = st.session_state.get("df")
    if df is None:
        st.info("Load a dataset first (Upload Dataset page).")
        return
    audit = ensure_audit()
    session = get_cleaning_session()
    current = session.current

    cleaned_audit = run_audit(current) if session.history else None
    cols = st.columns(4)
    with cols[0]:
        kpi_card("Original score", f"{audit['score']['overall']}",
                 audit["score"]["classification"])
    with cols[1]:
        if cleaned_audit:
            kpi_card("Cleaned score", f"{cleaned_audit['score']['overall']}",
                     cleaned_audit["score"]["classification"])
        else:
            kpi_card("Cleaned score", "—", "no operations yet")
    with cols[2]:
        kpi_card("Rows", f"{len(current):,}",
                 f"original {len(session.original):,}")
    with cols[3]:
        kpi_card("Operations applied", str(len(session.history)), "")
    st.write("")

    undo_col, reset_col, _ = st.columns([1, 1, 3])
    with undo_col:
        if st.button("↩ Undo", disabled=not session.undo_stack):
            session.undo()
            st.rerun()
    with reset_col:
        if st.button("⟲ Reset to original"):
            session.reset()
            st.rerun()

    st.divider()
    operation = st.selectbox("Cleaning operation", OPERATIONS)
    columns = list(current.columns)
    column = st.selectbox("Column", columns) if operation not in (
        "Remove duplicate rows", "Strip whitespace",
        "Drop rows with missing values",
    ) else None

    result = None
    try:
        if operation == "Impute missing values":
            strategy = st.selectbox(
                "Strategy",
                ["median", "mean", "mode", "constant", "ffill", "bfill"],
            )
            constant = None
            if strategy == "constant":
                constant = st.text_input("Constant value", "Unknown")
            result = ce.impute_missing(current, column, strategy, constant)
        elif operation == "Drop rows with missing values":
            scope = st.selectbox(
                "Scope", ["Any column"] + columns)
            result = ce.drop_missing_rows(
                current, None if scope == "Any column" else scope)
        elif operation == "Drop column":
            result = ce.drop_column(current, column)
        elif operation == "Remove duplicate rows":
            subset = st.multiselect(
                "Consider duplicates on (empty = all columns)", columns)
            keep = st.radio("Keep", ["first", "last"], horizontal=True)
            result = ce.remove_duplicates(
                current, subset or None, keep)
        elif operation == "Handle outliers":
            strategy = st.selectbox(
                "Strategy",
                ["cap", "winsorize", "remove", "flag"],
                format_func=lambda s: {
                    "cap": "Cap at IQR fences",
                    "winsorize": "Winsorize (1st/99th percentile)",
                    "remove": "Remove outlier rows",
                    "flag": "Retain and flag",
                }[s],
            )
            result = ce.handle_outliers(current, column, strategy)
        elif operation == "Strip whitespace":
            scope = st.selectbox("Scope", ["All text columns"] + columns)
            result = ce.strip_whitespace(
                current, None if scope == "All text columns" else scope)
        elif operation == "Standardise capitalisation":
            style = st.selectbox("Style", ["title", "upper", "lower"])
            result = ce.standardise_capitalisation(current, column, style)
        elif operation == "Normalise categories":
            result = ce.normalise_categories(current, column)
        elif operation == "Standardise dates":
            result = ce.standardise_dates(current, column)
        elif operation == "Convert column type":
            target = st.selectbox("Target type",
                                  ["numeric", "datetime", "string"])
            result = ce.convert_type(current, column, target)
    except Exception as exc:  # e.g. mean of a text column
        st.error(f"This operation does not apply here: {exc}")

    if result is not None:
        _preview(session, result)

    st.divider()
    st.subheader("Cleaned dataset preview")
    st.dataframe(current.head(20), width="stretch")

    dl1, dl2 = st.columns(2)
    with dl1:
        st.download_button(
            "⬇ Download cleaned dataset (CSV)",
            current.to_csv(index=False).encode(),
            file_name="cleaned_dataset.csv", mime="text/csv",
        )
    with dl2:
        buffer = io.BytesIO()
        current.to_excel(buffer, index=False, engine="openpyxl")
        st.download_button(
            "⬇ Download cleaned dataset (Excel)",
            buffer.getvalue(),
            file_name="cleaned_dataset.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    if session.history:
        st.divider()
        st.subheader("Cleaning history")
        st.dataframe(pd.DataFrame(session.history),
                     width="stretch", hide_index=True)
