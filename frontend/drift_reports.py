"""Drift & Reports page (Phase 6).

Reference vs current comparison (KS test, PSI, chi-square), distribution
charts, Excel/CSV/PDF audit report downloads, and analysis history.
"""

import pandas as pd
import plotly.express as px
import streamlit as st

from core.audit import run_audit
from core.data_loader import DatasetLoadError, load_dataset
from core.drift_detector import compare_datasets, drift_to_dataframe
from core.report_generator import (
    generate_excel_report, generate_issues_csv, generate_pdf_report,
)
from frontend.state import ensure_audit, get_cleaning_session, log_history
from frontend.theme import style_figure
from utils.constants import COLOURS, SUPPORTED_EXTENSIONS
from utils.validators import numeric_coercion


def _drift_section(df: pd.DataFrame) -> None:
    st.subheader("Data drift monitoring")
    st.caption(
        "Compares distributions between a reference and a current dataset "
        "(KS test + PSI for numerical, chi-square + PSI for categorical). "
        "This is data drift — input distributions changing — not concept "
        "drift, which needs labelled outcomes."
    )
    session = get_cleaning_session()
    has_cleaned = session is not None and bool(session.history)
    mode = st.radio(
        "Comparison",
        ["Original vs cleaned (this session)", "Upload reference & current"],
        horizontal=True,
    )
    reference = current = None
    if mode.startswith("Original"):
        if has_cleaned:
            reference, current = session.original, session.current
        else:
            st.info(
                "Apply at least one cleaning operation first, or upload two "
                "datasets to compare."
            )
    else:
        col1, col2 = st.columns(2)
        with col1:
            ref_file = st.file_uploader(
                "Reference dataset", type=SUPPORTED_EXTENSIONS, key="drift_ref")
        with col2:
            cur_file = st.file_uploader(
                "Current dataset", type=SUPPORTED_EXTENSIONS, key="drift_cur")
        try:
            if ref_file is not None:
                reference = load_dataset(ref_file.getvalue(), ref_file.name)
            if cur_file is not None:
                current = load_dataset(cur_file.getvalue(), cur_file.name)
        except DatasetLoadError as exc:
            st.error(str(exc))

    psi_threshold = st.slider(
        "PSI moderate-shift threshold", 0.05, 0.5, 0.1, 0.05)
    if reference is not None and current is not None:
        if st.button("▶ Run drift analysis", type="primary"):
            with st.spinner("Comparing distributions..."):
                st.session_state["drift_results"] = compare_datasets(
                    reference, current,
                    thresholds={"psi_moderate": psi_threshold},
                )
                st.session_state["drift_pair"] = (reference, current)
            log_history("Ran drift analysis")

    drift = st.session_state.get("drift_results")
    if drift is None:
        return
    st.write(drift["summary"])
    st.dataframe(drift_to_dataframe(drift), width="stretch", hide_index=True)
    if drift["schema"]["added_columns"] or drift["schema"]["removed_columns"] \
            or drift["schema"]["type_changes"]:
        st.write(f"**Schema drift:** {drift['schema']}")

    pair = st.session_state.get("drift_pair")
    numeric_drifted = [
        r["column"] for r in drift["columns"] if r["type"] == "numerical"
    ]
    if pair and numeric_drifted:
        column = st.selectbox("Compare distribution for", numeric_drifted)
        ref_values = numeric_coercion(pair[0][column]).dropna()
        cur_values = numeric_coercion(pair[1][column]).dropna()
        plot_df = pd.DataFrame({
            "value": pd.concat([ref_values, cur_values]),
            "dataset": (["Reference"] * len(ref_values)
                        + ["Current"] * len(cur_values)),
        })
        fig = px.histogram(
            plot_df, x="value", color="dataset", barmode="overlay",
            opacity=0.65, nbins=40,
            color_discrete_map={"Reference": COLOURS["primary"],
                                "Current": COLOURS["secondary"]},
        )
        st.plotly_chart(
            style_figure(fig, f"{column}: reference vs current"),
            width="stretch",
        )


def _reports_section(df: pd.DataFrame, audit: dict) -> None:
    st.subheader("Audit reports")
    session = get_cleaning_session()
    anomaly = st.session_state.get("anomaly_results")
    drift = st.session_state.get("drift_results")
    history = session.history if session else None
    cleaned_score = None
    if session and session.history:
        cleaned_score = run_audit(session.current)["score"]
    name = st.session_state.get("dataset_name", "Dataset")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.download_button(
            "⬇ Excel report",
            generate_excel_report(name, audit, anomaly, history, drift),
            file_name="datasentinel_audit_report.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    with col2:
        st.download_button(
            "⬇ Issues (CSV)",
            generate_issues_csv(audit),
            file_name="datasentinel_issues.csv", mime="text/csv",
        )
    with col3:
        st.download_button(
            "⬇ PDF report",
            generate_pdf_report(name, audit, anomaly, history, drift,
                                cleaned_score),
            file_name="datasentinel_audit_report.pdf",
            mime="application/pdf",
        )
    st.caption(
        "Reports include only sections you have run (anomaly, cleaning, "
        "drift appear once those steps are done)."
    )


def render() -> None:
    st.title("📈 Drift & Reports")
    df = st.session_state.get("df")
    if df is None:
        st.info("Load a dataset first (Upload Dataset page).")
        return
    audit = ensure_audit()
    _drift_section(df)
    st.divider()
    _reports_section(df, audit)
    history = st.session_state.get("analysis_history", [])
    if history:
        st.divider()
        st.subheader("Analysis history")
        st.dataframe(pd.DataFrame(history), width="stretch", hide_index=True)
